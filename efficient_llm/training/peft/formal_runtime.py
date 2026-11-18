"""Instrumentation only for the explicitly authorized formal_v1 pair; no HP changes."""
import json
import math
import os
from pathlib import Path
import signal
import threading
import time

from efficient_llm.core.common import ROOT, write_json  # noqa: E402

DIAGNOSTIC_DISCLAIMER = (
    "此 weight-space gradient mapping 是本项目的一阶诊断定义；论文对 Figure 1 的 "
    "combined-adapter gradient mapping 描述不够精确，因此不能把绝对数值视为论文 "
    "Figure 1 的严格复现。")


class FormalMonitor:
    """Flushed event/RSS logs plus a fail-closed sustained-memory guardian."""
    def __init__(self, root, phase):
        import psutil
        self.root = Path(root).resolve()
        if not self.root.is_relative_to(ROOT / "outputs" / "tara" / "formal_v1"):
            raise ValueError("Formal monitoring is confined to outputs/tara/formal_v1")
        self.root.mkdir(parents=True, exist_ok=True)
        self.process = psutil.Process()
        self.total = psutil.virtual_memory().total
        self.started = time.perf_counter()
        self.phase = phase
        self.context = {}
        self.peak = self.process.memory_info().rss
        self.step_peak = self.peak
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.events = (self.root / f"{phase}_events.jsonl").open("x")
        self.samples = (self.root / f"{phase}_rss.jsonl").open("x")
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.failure = None

    def __enter__(self):
        self.thread.start()
        self.emit({"event": "monitor_started", "memory_policy": {
            "sustained_rss_fraction": .90, "sustained_seconds": 5,
            "required_growth_bytes": 64 * 1024**2, "low_available_bytes": 384 * 1024**2,
            "hard_rss_fraction": .96, "hard_sustained_seconds": 2,
            "wsl_total_bytes": self.total}})
        return self

    def _record(self, event):
        import psutil
        rss = self.process.memory_info().rss
        self.peak = max(self.peak, rss)
        self.step_peak = max(self.step_peak, rss)
        return {"elapsed_seconds": time.perf_counter() - self.started,
                "rss_bytes": rss, "peak_rss_bytes": self.peak,
                "available_bytes": psutil.virtual_memory().available,
                "phase": self.phase, **self.context, **event}

    def emit(self, event):
        with self.lock:
            row = self._record(event)
            self.events.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            self.events.flush()
        print("FORMAL", json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        return row

    def progress(self, event):
        for key in ("group_index", "total_groups", "sample_index", "target_name"):
            if key in event:
                self.context[key] = event[key]
        return self.emit(event)

    def _watch(self):
        near = hard = None
        initial_near_rss = None
        while not self.stop.wait(.2):
            now = time.perf_counter()
            with self.lock:
                row = self._record({"event": "rss_sample"})
                self.samples.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                self.samples.flush()
            rss = row["rss_bytes"]
            if rss >= .90 * self.total and row["available_bytes"] < 384 * 1024**2:
                if near is None:
                    near, initial_near_rss = now, rss
            else:
                near = initial_near_rss = None
            if rss >= .96 * self.total:
                hard = now if hard is None else hard
            else:
                hard = None
            sustained = near is not None and now - near >= 5 and rss - initial_near_rss >= 64 * 1024**2
            excessive = hard is not None and now - hard >= 2
            if sustained or excessive:
                self.failure = "sustained near-limit growing RSS" if sustained else "sustained RSS >=96% WSL memory"
                failure = self.emit({"event": "memory_guard_stop", "reason": self.failure})
                write_json(self.root / "failure.json", failure)
                os.kill(os.getpid(), signal.SIGTERM)
                return

    def begin_step(self):
        self.step_peak = self.process.memory_info().rss

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        if exc is not None:
            self.emit({"event": "failed", "exception": str(exc), "exception_type": exc_type.__name__})
            write_json(self.root / "failure.json", {"phase": self.phase,
                       "exception": str(exc), "exception_type": exc_type.__name__})
        self.emit({"event": "monitor_finished", "success": exc is None})
        self.events.close()
        self.samples.close()


def parameter_nonfinite(model, gradients=False):
    import torch
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        value = p.grad if gradients else p
        if value is not None and not torch.isfinite(value).all():
            return name
    return None


def run_initial_diagnostic(model, tokenizer, rows, root, monitor):
    """All targets, same two fixed examples at 128 tokens; layer-bounded storage."""
    import torch
    from efficient_llm.training.peft.diagnostics import gradient_alignment_diagnostics  # noqa: E402
    from efficient_llm.training.peft.prepare import make_batches  # noqa: E402
    root = Path(root)
    batches = make_batches(tokenizer, rows.select(range(2)), 128)
    names = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
    modules, losses = {}, []
    start = time.perf_counter()
    for index, name in enumerate(names, 1):
        report = gradient_alignment_diagnostics(model, batches, [name], max_batches=2)
        layer = report["modules"][name]
        modules[name] = layer
        if index == 1:
            losses = [v["loss"] for v in layer["observations"]]
        monitor.emit({"event": "diagnostic_layer", "target_name": name,
                      "target_index": index, "total_targets": len(names),
                      "cosine": layer["cosine_similarity"], "aggregate": layer["aggregate"]})
    values = [v["cosine_similarity"] for v in modules.values() if v["cosine_similarity"] is not None]
    if not values:
        raise ValueError("No valid gradient diagnostic cosines")
    t = torch.tensor(values, dtype=torch.float64)
    result = {"disclaimer": DIAGNOSTIC_DISCLAIMER, "definition": report["direction"],
              "aggregation": report["aggregation"], "modules": modules,
              "summary": {"layers": len(names), "valid": len(values), "mean": float(t.mean()),
                          "median": float(t.quantile(.5)), "p10": float(t.quantile(.1)),
                          "p90": float(t.quantile(.9))},
              "sample_ids": [int(x) for x in rows["sample_id"][:2]], "max_length": 128,
              "initial_fixed_batch_loss": sum(losses) / len(losses),
              "seconds": time.perf_counter() - start}
    write_json(root / "gradient_diagnostic.json", result)
    return result


def make_guarded_trainer(base_class):
    """Same SFTTrainer algorithm with finite checks before clipping/optimizer."""
    class GuardedSFTTrainer(base_class):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            import torch
            result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            loss = result[0] if return_outputs else result
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Nonfinite training loss; optimizer not advanced")
            return result

        def training_step(self, model, inputs, *args, **kwargs):
            loss = super().training_step(model, inputs, *args, **kwargs)
            bad = parameter_nonfinite(model, gradients=True)
            if bad:
                raise FloatingPointError(f"Nonfinite accumulated gradient before clipping/optimizer: {bad}")
            return loss
    return GuardedSFTTrainer


def make_training_callback(callback_class, monitor, root, reference_loss):
    class TrainingTelemetry(callback_class):
        def __init__(self):
            self.steps = []
            self.explosion_count = 0
            self.path = Path(root) / "training_steps.jsonl"
            self.output = self.path.open("x")
            self.start = time.perf_counter()

        def on_step_begin(self, args, state, control, **kwargs):
            self.start = time.perf_counter()
            monitor.begin_step()
            monitor.context = {"optimizer_step": state.global_step + 1}

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            bad = parameter_nonfinite(model, gradients=True)
            if bad:
                raise FloatingPointError(f"Nonfinite pre-optimizer gradient: {bad}")

        def on_step_end(self, args, state, control, model=None, **kwargs):
            bad = parameter_nonfinite(model)
            if bad:
                raise FloatingPointError(f"Nonfinite adapter parameter after optimizer: {bad}")

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "loss" not in logs:
                return
            if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in logs.values()):
                raise FloatingPointError(f"Nonfinite trainer log: {logs}")
            row = {"step": state.global_step, "train_loss": logs["loss"], "loss": logs["loss"],
                   "learning_rate": logs.get("learning_rate"),
                   "seconds": time.perf_counter() - self.start,
                   "sampled_step_peak_rss_bytes": monitor.step_peak,
                   "rss_bytes": monitor.process.memory_info().rss,
                   "nonfinite_loss": False, "nonfinite_gradient": False,
                   "grad_norm": logs.get("grad_norm")}
            self.steps.append(row)
            self.output.write(json.dumps(row, allow_nan=False) + "\n")
            self.output.flush()
            monitor.emit({"event": "training_step", **row})
            # One order of magnitude above normal loss, for 3 consecutive steps.
            # Factor norm imbalance and ordinary loss fluctuations are NOT gates.
            threshold = 10 * max(float(reference_loss), .1)
            self.explosion_count = self.explosion_count + 1 if logs["loss"] > threshold else 0
            if self.explosion_count >= 3:
                raise FloatingPointError(f"Sustained loss explosion: 3 steps > {threshold:.6g}")

        def on_train_end(self, args, state, control, **kwargs):
            self.output.close()
    return TrainingTelemetry()
