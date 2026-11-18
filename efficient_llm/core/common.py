"""Small shared CPU helpers; no custom training or LoRA implementation."""
import json
import os
from pathlib import Path
import random
import resource
import threading
import time

# Keep downloads and temporary artifacts inside this project.
# This module lives at <repo>/efficient_llm/core/common.py; ROOT is the canonical
# project root for every other module, so it must stay two levels above this file.
ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL_NAME = 'Qwen/Qwen3.5-0.8B'
# Revision recorded by the frozen research protocol; local merged paths are unaffected.
BASE_MODEL_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


def model_revision_kwargs(model_name_or_path):
    return {'revision': BASE_MODEL_REVISION} if model_name_or_path == BASE_MODEL_NAME else {}

os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def configure_runtime(threads=4, seed=3407):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def math_prompt(question):
    return question + '\nPlease solve step by step and end with "#### <number>".'


def load_tokenizer(model_name_or_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name_or_path, **model_revision_kwargs(model_name_or_path))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model(model_name_or_path, adapter_path=None):
    import torch
    from transformers import AutoModelForCausalLM
    tok = load_tokenizer(model_name_or_path)
    # AutoModelForCausalLM selects the text-only implementation for hybrid models.
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype=torch.float32, attn_implementation="sdpa",
        **model_revision_kwargs(model_name_or_path),
    ).to("cpu")
    # The model text config uses endoftext; chat completion should stop at im_end.
    # Apply identically to base, adapter and independently reloaded merged models.
    model.config.eos_token_id = tok.eos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    if adapter_path:
        from peft import PeftModel
        from efficient_llm.training.peft.checkpoint import restore_tara_residual  # noqa: E402
        restore_tara_residual(model, adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
    return model.eval(), tok


def gsm8k_subset(split, n, seed=3407):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    ds = ds.add_column("sample_id", list(range(len(ds))))
    return ds.shuffle(seed=seed).select(range(min(n, len(ds))))


def chat_text(tokenizer, messages, generation=False):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation,
        enable_thinking=False,
    )


def generate(model, tokenizer, prompt, max_new_tokens=256):
    import torch
    text = chat_text(tokenizer, [{"role": "user", "content": prompt}], True)
    start = time.perf_counter()
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    n = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=0.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id,
        )[0, n:]
    response = tokenizer.decode(ids, skip_special_tokens=True)
    elapsed = time.perf_counter() - start
    return {"text": response, "prompt_tokens": n, "generated_tokens": len(ids),
            "latency_seconds": elapsed, "tokens_per_second": len(ids) / elapsed}


class MemoryMonitor:
    """Sample this process RSS at 50ms; ru_maxrss is lifetime high-water RSS."""
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.before = self.process.memory_info().rss
        self.peak = self.before
        self.available_before = psutil.virtual_memory().available
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.after = self.process.memory_info().rss
        self.peak = max(self.peak, self.after)

    def as_dict(self):
        return {"rss_before_bytes": self.before, "rss_after_bytes": self.after,
                "sampled_peak_rss_bytes": self.peak,
                "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "system_available_before_bytes": self.available_before,
                "sampling_interval_seconds": 0.05}


def directory_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
