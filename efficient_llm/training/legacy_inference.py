#!/usr/bin/env python3
"""Greedy, text-only CPU inference on a base, adapter, or merged model."""
import argparse
import json
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import configure_runtime, generate, load_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--adapter_path")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    configure_runtime(args.threads)
    model, tok = load_model(args.model_name_or_path, args.adapter_path)
    print(json.dumps(generate(model, tok, args.prompt, args.max_new_tokens), indent=2))


if __name__ == "__main__":
    main()
