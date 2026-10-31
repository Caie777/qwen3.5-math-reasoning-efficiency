#!/usr/bin/env python3
"""Small serial end-to-end benchmark, one measured run/case after warmup."""
import argparse
import time
from common import MemoryMonitor, configure_runtime, generate, load_model, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="outputs/merged")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", default="outputs/benchmarks/transformers.json")
    args = p.parse_args()
    configure_runtime(args.threads)
    from pathlib import Path
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    cases = [
        ("A_short_prompt_short_output", "What is 12 times 7? Explain briefly.", 32),
        ("B_long_prompt_short_output", (
            "A school is organizing a book sale. Each student brings 3 books. "
            "There are 24 students in each classroom and 8 classrooms. "
            "The school library contributes 120 additional books. "
            "Only half the books are sold on the first day. "
        ) * 5 + "How many books were sold on the first day? Answer briefly.", 32),
        ("C_short_prompt_long_output", "Explain step by step how to calculate 125 times 48.", 96),
    ]
    start = time.perf_counter()
    with MemoryMonitor() as load_mem:
        model, tok = load_model(args.model_name_or_path)
    load_seconds = time.perf_counter()-start
    warmup = generate(model, tok, "Compute 1+1.", 8)
    results = []
    for name, prompt, limit in cases:
        with MemoryMonitor() as mem:
            response = generate(model, tok, prompt, limit)
        item = {"case": name, "prompt": prompt, "max_new_tokens": limit,
                **response, "memory": mem.as_dict()}
        results.append(item)
        print(name, response['latency_seconds'], response['tokens_per_second'], flush=True)
    write_json(args.output, {
        "model": args.model_name_or_path, "dtype": "float32", "device": "cpu",
        "threads": args.threads, "decoding": "greedy, enable_thinking=False",
        "method": "1 warmup (8 token cap); 1 run per case; end-to-end includes tokenize/decode, excludes model loading",
        "load_seconds": load_seconds, "load_memory": load_mem.as_dict(),
        "warmup": warmup, "cases": results,
        "tokens_per_second_definition": "generated tokens / end-to-end latency; includes prefill, not decode-only"})


if __name__ == "__main__":
    main()
