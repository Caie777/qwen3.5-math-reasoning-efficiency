#!/usr/bin/env python3
"""Small non-streaming OpenAI HTTP benchmark; server started separately."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.error
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="mvp")
    p.add_argument("--model_source", required=True, help="Actual model path/id, not just served alias")
    p.add_argument("--dtype", required=True, choices=["float32", "bfloat16"], help="Match the server launch log")
    p.add_argument("--output", default="outputs/benchmarks/vllm.json")
    p.add_argument("--server_pid", type=int)
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--concurrency", type=int, default=2, choices=[2, 4])
    p.add_argument("--skip_long_prompt", action="store_true", help="Fallback: only concurrency 1 and 2")
    p.add_argument("--max_tokens", type=int, default=8)
    p.add_argument("--long_repeat", type=int, default=1, help="Long-context block repeat count; actual token counts come from HTTP")
    args = p.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    if args.requests < args.concurrency or args.max_tokens < 1 or args.long_repeat < 1:
        p.error("requests must be >= concurrency; max_tokens and long_repeat must be positive")
    # Disable proxies only for the explicitly configured local API endpoint.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(prompt, limit):
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": 0, "max_tokens": limit, "stream": False, "seed": 3407,
                   "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(args.base_url+"/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        try:
            with opener.open(req, timeout=600) as resp:
                body, status = resp.read().decode(), resp.status
            data = json.loads(body)
            usage = data.get("usage", {})
            tokens = usage.get("completion_tokens")
            elapsed = time.perf_counter()-start
            return {"request": payload, "http_status": status, "response": data,
                    "latency_seconds": elapsed, "prompt_tokens": usage.get("prompt_tokens"),
                    "output_tokens": tokens, "output_tokens_per_second": tokens/elapsed if tokens is not None else None,
                    "success": bool(data.get("choices"))}
        except urllib.error.HTTPError as exc:
            return {"request": payload, "success": False, "http_status": exc.code,
                    "error": exc.read().decode(), "latency_seconds": time.perf_counter()-start}
        except Exception as exc:
            return {"request": payload, "success": False, "error": repr(exc),
                    "latency_seconds": time.perf_counter()-start}

    def rss_tree():
        if not args.server_pid:
            return None
        import psutil
        try:
            root = psutil.Process(args.server_pid)
            return sum(proc.memory_info().rss for proc in [root]+root.children(recursive=True)
                       if proc.is_running())
        except psutil.Error:
            return None

    short = "What is 12 times 7? Explain briefly."
    long = ("A school has 8 classrooms of 24 students. Each student brings 3 books. "
            "The library contributes 120 books. Half are sold on the first day. ")*args.long_repeat
    cases = [("short_c1", 1, short), ("short_c"+str(args.concurrency), args.concurrency, short)]
    if not args.skip_long_prompt:
        cases.append(("long_c1", 1, long+"How many books were sold on the first day? Answer briefly."))
    with opener.open(args.base_url+"/models", timeout=30) as response:
        discovery = json.load(response)
    if args.model not in [m["id"] for m in discovery["data"]]:
        raise ValueError("Served model alias not present in /v1/models")
    warmup = request("Compute 1+1.", 8)
    result = {"config": vars(args), "model_discovery": discovery, "warmup": warmup, "cases": [], "ttft": None, "tpot": None,
              "method": f"non-streaming; one warmup; {args.requests} requests/case; token counts from HTTP usage only",
              "memory_note": "sampled sum RSS of server process tree; shared pages can be counted more than once",
              "rate_note": "total output tokens / group wall time, including HTTP and prefill; not decode-only"}
    def save():
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
    if not warmup["success"]:
        result["status"] = "warmup_failed"
        save()
        raise SystemExit(1)
    for name, concurrency, prompt in cases:
        samples = []
        stop = threading.Event()
        def sample():
            while not stop.wait(0.1):
                try:
                    value = rss_tree()
                    if value is not None:
                        samples.append(value)
                except (OSError, ProcessLookupError):
                    pass
        thread = threading.Thread(target=sample, daemon=True)
        before = rss_tree()
        thread.start()
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            records = list(pool.map(lambda _: request(prompt, args.max_tokens), range(args.requests)))
        wall = time.perf_counter()-start
        stop.set()
        thread.join()
        after = rss_tree()
        successes = [r for r in records if r["success"]]
        counts = [r.get("output_tokens") for r in successes]
        total = sum(counts) if counts and all(n is not None for n in counts) else None
        case = {"case": name, "concurrency": concurrency, "requests": records,
                "wall_seconds": wall, "successful_requests": len(successes),
                "mean_latency_seconds": statistics.mean(r["latency_seconds"] for r in successes) if successes else None,
                "requests_per_second": len(successes)/wall,
                "total_output_tokens": total, "output_tokens_per_second": total/wall if total is not None else None,
                "rss_before_bytes": before, "rss_after_bytes": after,
                "sampled_peak_tree_rss_bytes": max(samples+[x for x in (before,after) if x is not None], default=None)}
        result["cases"].append(case)
        print(name, case["mean_latency_seconds"], case["output_tokens_per_second"], flush=True)
        save()
    failed = any(not r["success"] for c in result["cases"] for r in c["requests"])
    result["status"] = "completed_with_errors" if failed else "completed"
    save()
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
