#!/usr/bin/env python3
"""Merge a saved PEFT adapter and verify independent Transformers reload."""
import argparse
import gc
import time
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import MemoryMonitor, configure_runtime, directory_bytes, generate, gsm8k_subset, load_model, math_prompt, write_json  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter_path", default="outputs/lora")
    p.add_argument("--output_dir", default="outputs/merged")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--summary", default="outputs/experiments/merge_summary.json")
    args = p.parse_args()
    from pathlib import Path
    if Path(args.output_dir).exists():
        raise FileExistsError(args.output_dir)
    configure_runtime(args.threads)
    start = time.perf_counter()
    with MemoryMonitor() as mem:
        model, tok = load_model(args.model_name_or_path, args.adapter_path)
        merged = model.merge_and_unload()
        merged.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size="2GB")
        tok.save_pretrained(args.output_dir)
        del merged, model, tok
        gc.collect()
        # No adapter or remote base model is passed for this reload.
        standalone, tok = load_model(args.output_dir)
        sample = gsm8k_subset("test", 1)[0]
        output = generate(standalone, tok, math_prompt(sample["question"]), 256)
    write_json(args.summary, {
        "status": "completed", "config": vars(args), "merged_bytes": directory_bytes(args.output_dir),
        "total_seconds": time.perf_counter()-start, "memory": mem.as_dict(),
        "independent_reload": True, "sample_id": sample["sample_id"],
        "question": sample["question"], "ground_truth": sample["answer"], "generation": output})
    print(output["text"])


if __name__ == "__main__":
    main()
