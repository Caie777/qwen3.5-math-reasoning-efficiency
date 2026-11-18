"""Performance measurement: ported from the three root benchmark_*.py scripts.

Provenance (each semantic below was carried over, not invented):

``benchmark_transformers.py``
  * fixed cases with explicit (prompt, max_new_tokens) budgets;
  * warmup generation before any measurement, and warmup excluded from the summary;
  * end-to-end latency = tokenize + generate + decode, model loading reported apart;
  * ``load_seconds`` and load-time memory reported separately.

``benchmark_vllm.py``
  * non-streaming OpenAI HTTP client, request wall time around the full response read;
  * per-request ``output_tokens_per_second`` and a group-level
    ``output_tokens_per_second`` = total tokens / group wall time;
  * token counts come from HTTP ``usage`` ONLY;
  * optional server process-tree RSS sampling (``sum RSS`` caveat preserved);
  * a failed request is recorded as a failure and is never a zero-latency success.

``benchmark_inference_optimization.py``
  * server-native timings (vLLM percentiles, llama.cpp ``timings``) are retained
    verbatim under ``native`` and are explicitly NOT cross-backend comparable;
  * resource statistics are reported with their measurement scope and caveats
    (sampling interval, shared-page double counting, missed peaks).

Everything unmeasurable here is ``None`` with a reason: this harness is
non-streaming, so TTFT / TPOT / ITL cannot be measured and are not estimated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import statistics
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

PERF_SCHEMA_VERSION = 1
UNMEASURED = {"ttft_seconds": "the client is non-streaming; no first-token timestamp exists",
              "tpot_seconds": "the client is non-streaming; per-token timings do not exist",
              "itl_seconds": "the client is non-streaming; inter-token latency does not exist"}


# --------------------------------------------------------------------------- #
# RSS sampling (ported from common.MemoryMonitor and benchmark_vllm.rss_tree)
# --------------------------------------------------------------------------- #
def _read_rss_bytes(pid: Optional[int] = None) -> Optional[int]:
    """RSS in bytes from /proc/<pid>/status, or None when it is not readable."""
    target = f"/proc/{pid if pid is not None else 'self'}/status"
    try:
        with open(target, "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def process_tree_rss_bytes(pid: Optional[int] = None) -> Optional[int]:
    """Sum RSS of a process and its descendants; None if unsupported/unavailable.

    Shared pages can be counted more than once, exactly as in benchmark_vllm.py.
    """
    import os

    root = pid if pid is not None else os.getpid()
    total = _read_rss_bytes(root)
    if total is None:
        return None
    try:
        children = set()
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", "r", encoding="ascii", errors="replace") as handle:
                    fields = handle.read().rsplit(")", 1)[-1].split()
                ppid = int(fields[1])
            except (OSError, ValueError, IndexError):
                continue
            if ppid == root:
                children.add(int(entry))
        for child in children:
            value = _read_rss_bytes(child)
            if value is not None:
                total += value
    except OSError:
        return None
    return total


class RssMonitor:
    """Sample RSS at a fixed interval; peak is the max observed sample.

    Ported from ``common.MemoryMonitor`` (50 ms) and ``benchmark_vllm.sample()``
    (100 ms tree polling). Caveats are returned with the numbers.
    """

    def __init__(self, pid: Optional[int] = None, interval_seconds: float = 0.1,
                 clock: Callable[[], float] = time.perf_counter, tree: bool = False):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.pid = pid
        self.interval = interval_seconds
        self.clock = clock
        self.tree = tree
        self._stop = threading.Event()
        self._thread = None
        self.samples = []
        self.before = None
        self.after = None

    def read(self):
        return process_tree_rss_bytes(self.pid) if self.tree else _read_rss_bytes(self.pid)

    def _loop(self):
        while not self._stop.wait(self.interval):
            value = self.read()
            if value is not None:
                self.samples.append(value)

    def __enter__(self):
        self.before = self.read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.after = self.read()
        if self.after is not None:
            self.samples.append(self.after)
        return False

    def peak(self) -> Optional[int]:
        values = list(self.samples) + [value for value in (self.before, self.after) if value is not None]
        return max(values) if values else None

    def as_dict(self) -> dict:
        return {"rss_before_bytes": self.before, "rss_after_bytes": self.after,
                "sampled_peak_rss_bytes": self.peak(),
                "sampling_interval_seconds": self.interval,
                "sample_count": len(self.samples),
                "scope": ("sum RSS of the process tree" if self.tree else "this process's RSS"),
                "caveat": ("shared pages can be counted more than once and samples can miss the true peak"
                           if self.tree else "samples can miss the true peak")}


# --------------------------------------------------------------------------- #
# Latency statistics
# --------------------------------------------------------------------------- #
def nearest_rank_p95(sorted_values: Sequence[float]) -> Optional[float]:
    """Nearest-rank p95: sorted[ceil(0.95*n)-1]; no interpolation."""
    if not sorted_values:
        return None
    ordered = sorted(sorted_values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def latency_summary(values: Sequence[float]) -> Optional[dict]:
    values = [value for value in values if value is not None]
    if not values:
        return None
    ordered = sorted(values)
    return {"count": len(ordered), "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "p95": nearest_rank_p95(ordered), "min": ordered[0], "max": ordered[-1],
            "percentile_rule": "nearest-rank: sorted[ceil(0.95*n)-1]"}


# --------------------------------------------------------------------------- #
# Per-case measurement
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PerfCase:
    name: str
    prompt: str
    max_new_tokens: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("case name must be a nonempty string")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError(f"case {self.name}: prompt must be a nonempty string")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError(f"case {self.name}: max_new_tokens must be a positive integer")


# Fixed cases carried over verbatim from benchmark_transformers.py.
DEFAULT_CASES = (
    PerfCase("A_short_prompt_short_output", "What is 12 times 7? Explain briefly.", 32),
    PerfCase("B_long_prompt_short_output", (
        "A school is organizing a book sale. Each student brings 3 books. "
        "There are 24 students in each classroom and 8 classrooms. "
        "The school library contributes 120 additional books. "
        "Only half the books are sold on the first day. ") * 5
        + "How many books were sold on the first day? Answer briefly.", 32),
    PerfCase("C_short_prompt_long_output",
             "Explain step by step how to calculate 125 times 48.", 96),
)
WARMUP_CASE = PerfCase("warmup", "Compute 1+1.", 8)


def _one_call(backend, prompt: str, max_new_tokens: int, clock) -> dict:
    started = clock()
    result = backend.generate(prompt, max_new_tokens=max_new_tokens)
    elapsed = clock() - started
    text = getattr(result, "text", None)
    if not isinstance(text, str):
        raise ValueError("backend result.text must be a string")
    tokens = getattr(result, "generated_tokens", None)
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0):
        raise ValueError("generated_tokens must be a non-negative integer or null")
    prompt_tokens = getattr(result, "prompt_tokens", None)
    if prompt_tokens is not None and (isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int)
                                      or prompt_tokens < 0):
        raise ValueError("prompt_tokens must be a non-negative integer or null")
    metrics = getattr(result, "backend_metrics", None) or {}
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": tokens,
        "latency_seconds": elapsed,
        "backend_latency_seconds": getattr(result, "latency_seconds", None),
        "finish_reason": getattr(result, "finish_reason", None),
        # HTTP/engine-derived rate, kept only when a token count really exists.
        "output_tokens_per_second": (tokens / elapsed if tokens is not None and elapsed > 0 else None),
        "native": dict(metrics) if isinstance(metrics, Mapping) else {},
    }


def measure_case(backend, case: PerfCase, *, repeats: int = 1, clock=time.perf_counter,
                 monitor_factory=None) -> dict:
    """Measure one case; warmup is NOT included (a caller passes a fresh backend)."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    responses = []
    monitor = monitor_factory() if monitor_factory else None
    if monitor is not None:
        monitor.__enter__()
    try:
        for _ in range(repeats):
            responses.append(_one_call(backend, case.prompt, case.max_new_tokens, clock))
    finally:
        if monitor is not None:
            monitor.__exit__(None, None, None)
    walls = [response["latency_seconds"] for response in responses]
    group_wall = sum(walls)
    counts = [response["generated_tokens"] for response in responses]
    total_tokens = None if any(value is None for value in counts) else sum(counts)
    return {
        "case": case.name,
        "prompt": case.prompt,
        "max_new_tokens": case.max_new_tokens,
        "repeats": repeats,
        "responses": responses,
        "group_wall_seconds": group_wall,
        "latency_seconds": latency_summary(walls),
        "total_output_tokens": total_tokens,
        "output_tokens_per_second": (total_tokens / group_wall
                                     if total_tokens is not None and group_wall > 0 else None),
        "rate_note": ("total output tokens / group wall time; includes HTTP/queueing/prefill, "
                      "NOT decode-only throughput"),
        "memory": monitor.as_dict() if monitor is not None else None,
        "ttft_seconds": None,
        "tpot_seconds": None,
        "itl_seconds": None,
    }


def run_perf(backend, cases: Optional[Sequence[PerfCase]] = None, *, warmup: Optional[PerfCase] = WARMUP_CASE,
             repeats: int = 1, clock=time.perf_counter, monitor_factory=None,
             load_seconds: Optional[float] = None, load_memory: Optional[dict] = None) -> dict:
    """Run the fixed-case benchmark. Warmup runs are reported but never summarised."""
    chosen = tuple(cases or DEFAULT_CASES)
    if not chosen:
        raise ValueError("at least one case is required")
    # Validate every argument BEFORE the first generation: an invalid benchmark
    # must not burn a warmup call (or mutate a real server's cache).
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    for case in chosen:
        if not isinstance(case, PerfCase):
            raise ValueError(f"cases must contain PerfCase instances, got {type(case).__name__}")
    if warmup is not None and not isinstance(warmup, PerfCase):
        raise ValueError("warmup must be a PerfCase or None")
    warmup_record = None
    if warmup is not None:
        warmup_record = _one_call(backend, warmup.prompt, warmup.max_new_tokens, clock)
        warmup_record["case"] = warmup.name
    measured = [measure_case(backend, case, repeats=repeats, clock=clock,
                             monitor_factory=monitor_factory) for case in chosen]
    metadata = {}
    describe = getattr(backend, "metadata", None)
    if callable(describe):
        metadata = dict(describe())
    all_walls = [wall for case in measured for wall in [case["group_wall_seconds"]]]
    total_tokens = [case["total_output_tokens"] for case in measured]
    summed = (sum(total_tokens) if all(value is not None for value in total_tokens) else None)
    total_wall = sum(all_walls)
    return {
        "schema_version": PERF_SCHEMA_VERSION,
        "method": ("fixed cases; one warmup generation excluded from every summary; "
                   f"{repeats} measured run(s) per case; end-to-end latency includes tokenize/"
                   "generate/decode and excludes model loading"),
        "backend_metadata": metadata,
        "load_seconds": load_seconds,
        "load_memory": load_memory,
        "warmup": warmup_record,
        "cases": measured,
        "latency_seconds": latency_summary(all_walls),
        "total_output_tokens": summed,
        "output_tokens_per_second": (summed / total_wall if summed is not None and total_wall > 0 else None),
        "tokens_per_second_definition": ("generated tokens / end-to-end latency; includes prefill, "
                                         "not decode-only"),
        "ttft_seconds": None,
        "tpot_seconds": None,
        "itl_seconds": None,
        "unmeasured": dict(UNMEASURED),
        "native_timings_note": ("server-native timings under each response's `native` are retained "
                                "verbatim from the engine and are NOT comparable across backends "
                                "(different units, different boundaries)"),
        "memory_note": ("process RSS only; a server's memory must be sampled on the server side and "
                        "a client's RSS must never be reported as server memory"),
    }


# --------------------------------------------------------------------------- #
# Concurrency (ported from benchmark_vllm.py, disabled by default)
# --------------------------------------------------------------------------- #
def run_concurrency(backend, case: PerfCase, *, requests: int, concurrency: int,
                    clock=time.perf_counter) -> dict:
    """Group wall time for N concurrent requests (ported from benchmark_vllm.py).

    Off by default because it needs a real server. Failures are counted, never
    replaced by a zero-latency success.
    """
    if type(requests) is not int or requests < 1:
        raise ValueError("requests must be a positive integer")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if concurrency > requests:
        raise ValueError("concurrency must not exceed requests")
    from concurrent.futures import ThreadPoolExecutor

    errors = []

    def one():
        try:
            return _one_call(backend, case.prompt, case.max_new_tokens, clock)
        except Exception as exc:  # recorded as a failure
            errors.append(f"{type(exc).__name__}: {exc}"[:300])
            return None

    started = clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: one(), range(requests)))
    wall = clock() - started
    successes = [result for result in results if result is not None]
    counts = [result["generated_tokens"] for result in successes]
    total = sum(counts) if counts and all(value is not None for value in counts) else None
    return {
        "case": case.name, "concurrency": concurrency, "requests": requests,
        "wall_seconds": wall, "successful_requests": len(successes),
        "failed_requests": len(errors), "errors": errors,
        "mean_latency_seconds": (statistics.mean(result["latency_seconds"] for result in successes)
                                 if successes else None),
        "requests_per_second": len(successes) / wall if wall > 0 else None,
        "total_output_tokens": total,
        "output_tokens_per_second": total / wall if total is not None and wall > 0 else None,
        "ttft_seconds": None,
        "concurrency_note": "group wall time for a fixed request count; not a saturation or SLA study",
    }


def system_environment() -> dict:
    """Software environment for a run record. Values that cannot be read are None."""
    import os
    import platform

    info = {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count_logical": os.cpu_count(),
        "gpu": None,
        "gpu_note": "no CUDA/MPS device probe is performed by this stdlib-only harness",
        "packages": {},
    }
    for name in ("torch", "transformers", "peft", "datasets", "sympy", "numpy", "vllm"):
        try:
            import importlib

            info["packages"][name] = getattr(importlib.import_module(name), "__version__", None)
        except Exception:
            info["packages"][name] = None
    try:
        info["memory_total_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        info["memory_total_bytes"] = None
    return info
