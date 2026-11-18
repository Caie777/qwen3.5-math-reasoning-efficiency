#!/usr/bin/env python3
"""Checkpoint-only per-rank L2 balancing preparation; NO training/calibration/eval."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import time

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import ROOT, MemoryMonitor, configure_runtime, load_model, write_json  # noqa: E402

INIT = ROOT / "outputs/tara/formal_v1/tara/init_checkpoint"
REFERENCE_CONFIG = ROOT / "outputs/tara/tara-study-tara/results/train_tara-study-tara_config.json"


def balance_config_check(args, reference_path=REFERENCE_CONFIG):
    """Compare against the actually executed original-TaRA run, not its old plan."""
    from efficient_llm.training.sft import build_sft_config  # noqa: E402
    from efficient_llm.training.peft.presets import IDENTITY_FIELDS  # noqa: E402
    reference = json.loads(Path(reference_path).read_text())
    old_cli = {"tara_factor_balance": "none", **reference["cli"]}
    new_cli = vars(args)
    if Path(new_cli["tara_init_checkpoint"]).resolve() != Path(old_cli["tara_init_checkpoint"]).resolve():
        raise ValueError("Balanced run must restore the same existing TaRA initialization checkpoint")
    differences = {k: {"before": old_cli.get(k), "after": new_cli.get(k)}
                   for k in old_cli.keys() | new_cli.keys()
                   if k not in IDENTITY_FIELDS and old_cli.get(k) != new_cli.get(k)}
    expected = {"tara_factor_balance": {"before": "none", "after": "per_rank_l2"}}
    if differences != expected:
        raise ValueError(f"Balanced experiment changes settings beyond factor parameterization: {differences}")
    current = build_sft_config(args).to_dict()
    # Tokenizer resolves these two values inside SFTTrainer. This prep never
    # constructs a Trainer/optimizer; same base tokenizer is loaded separately.
    identity = {"output_dir", "logging_dir", "run_name"}
    late_bound = {"eos_token", "pad_token"}
    sft_diff = {k: {"before": reference["sft_config"].get(k), "after": current.get(k)}
                for k in reference["sft_config"].keys() | current.keys()
                if k not in identity | late_bound and reference["sft_config"].get(k) != current.get(k)}
    if sft_diff:
        raise ValueError(f"Effective SFT configuration changed: {sft_diff}")
    actual_versions = {name: version(name) for name in reference["runtime_versions"]}
    if actual_versions != reference["runtime_versions"]:
        raise ValueError("Runtime versions differ from original TaRA training")
    return {"passed": True, "reference_config": str(reference_path), "cli_diff": differences,
            "sft_nonidentity_diff": sft_diff, "identity_sft_fields": sorted(identity),
            "late_bound_tokenizer_fields": sorted(late_bound), "runtime_versions": actual_versions,
            "new_cli": new_cli, "new_sft_config_before_tokenizer_binding": current,
            "optimizer_state": "new AdamW will be constructed only by future train.py; no old optimizer is restored"}


def load_verified_tara_init(base_model, checkpoint=INIT):
    from efficient_llm.training.peft.checkpoint import load_tara_checkpoint, verify_tara_checkpoint  # noqa: E402
    checkpoint = Path(checkpoint).resolve()
    receipt = json.loads((checkpoint.parent / "init_checkpoint_verified.json").read_text())
    if not receipt.get("passed"):
        raise ValueError("TaRA initialization checkpoint did not pass independent reload verification")
    manifest = verify_tara_checkpoint(checkpoint)
    if manifest != receipt["checkpoint_manifest"]:
        raise ValueError("TaRA initialization checkpoint changed after verification")
    if manifest["metadata"].get("optimizer_steps") != 0:
        raise ValueError("Balancing must load a step-0 initialization, not a trained adapter")
    if manifest["metadata"]["initialization_report"].get("method") != "tara":
        raise ValueError("Checkpoint is not a TaRA initialization")
    return load_tara_checkpoint(base_model, checkpoint, is_trainable=True, restore_rng=True), manifest


def _residual_fingerprints(model):
    """Stream bytes from one target at a time, without cloning the full model."""
    result = {}
    for name, m in model.named_modules():
        if not hasattr(m, "lora_A") or not hasattr(m, "base_layer"):
            continue
        digest = hashlib.sha256()
        arrays = [m.base_layer.weight]
        if m.base_layer.bias is not None:
            arrays.append(m.base_layer.bias)
        for tensor in arrays:
            a = tensor.detach().contiguous().numpy().view("uint8").reshape(-1)
            for start in range(0, a.size, 1024 * 1024):
                digest.update(memoryview(a[start:start + 1024 * 1024]))
        result[name] = digest.hexdigest()
    return result


def apply_balance_before_optimizer(model, probe_batch):
    """The one shared installation point used by train.py and the no-step smoke.

    Call after verified checkpoint restoration, before any Trainer/optimizer.
    No residual/scaling/flags/RNG or optimizer state is modified by balancing.
    """
    import numpy as np
    import torch
    from efficient_llm.training.peft.factor_balance import balance_model_lora_factors_per_rank_l2  # noqa: E402
    from efficient_llm.training.peft.prepare import errors  # noqa: E402
    modes = {module: module.training for module in model.modules()}
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    before_residuals = _residual_fingerprints(model)
    try:
        model.eval()
        with torch.no_grad():
            before = model(**probe_batch).logits.detach().clone()
        report = balance_model_lora_factors_per_rank_l2(model)
        with torch.no_grad():
            after = model(**probe_batch).logits
            preservation = errors(after, before)
        report["full_model_logits_invariance"] = preservation
        report["function_check_mode"] = "eval; same exact input before and after balancing"
        report["residuals_bitwise_unchanged"] = before_residuals == _residual_fingerprints(model)
        report["optimizer_created"] = False
        report["calibration_repeated"] = False
        if not report["residuals_bitwise_unchanged"]:
            raise RuntimeError("Factor balancing altered frozen residual weights/bias")
        if preservation["relative_error"] > 2e-5 or preservation["max_abs_error"] > 2e-3:
            raise RuntimeError(f"Balancing function preservation failed: {preservation}")
        return report
    finally:
        for module, mode in modes.items():
            module.training = mode
        torch.set_rng_state(rng[0])
        random.setstate(rng[1])
        np.random.set_state(rng[2])


def validate_preparation_output(output_dir, checkpoint):
    out, source = Path(output_dir).resolve(), Path(checkpoint).resolve()
    if out.exists() or not out.is_relative_to(ROOT / "outputs/tara"):
        raise ValueError("Use a new directory under outputs/tara; never overwrite experiments")
    if out.is_relative_to(source):
        raise ValueError("Preparation output cannot be inside the source checkpoint")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=str(INIT))
    p.add_argument("--output_dir", default="outputs/tara/balance_preparation")
    args = p.parse_args()
    out = validate_preparation_output(args.output_dir, args.checkpoint)
    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(ROOT / ".cache/huggingface/datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from efficient_llm.training.sft import parse_args  # noqa: E402
    cli = parse_args(["--preset", "tara-study-tara-balanced", "--tara_init_checkpoint", args.checkpoint])
    check = balance_config_check(cli)
    configure_runtime(cli.threads, cli.seed)
    import torch
    from efficient_llm.training.peft.prepare import make_batches  # noqa: E402
    out.mkdir(parents=True)
    write_json(out / "config_check.json", check)
    started = time.perf_counter()
    with MemoryMonitor() as memory:
        base, tokenizer = load_model(cli.model_name_or_path)
        base.config.use_cache = False
        model, manifest = load_verified_tara_init(base, args.checkpoint)
        model.config.use_cache = False
        names = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
        if len(names) != 96 or len(manifest["target_modules"]) != 96:
            raise ValueError("Expected all 96 original TaRA targets")
        for n, m in model.named_modules():
            if n in names and (m.r["default"] != cli.lora_r or m.lora_alpha["default"] != cli.lora_alpha):
                raise ValueError("Loaded rank/alpha differ from the original experiment")
        fixed = json.loads((ROOT / "outputs/tara/preparation/fixed_gsm8k_256.json").read_text())
        row = fixed["samples"][0]
        batch = make_batches(tokenizer, [row], 128)[0]
        rng = torch.random.get_rng_state().clone()
        report = apply_balance_before_optimizer(model, batch)
        if not torch.equal(rng, torch.random.get_rng_state()):
            raise RuntimeError("Balancing consumed torch RNG state")
        report.update(checkpoint=str(Path(args.checkpoint).resolve()),
                      checkpoint_manifest_sha256=hashlib.sha256(
                          (Path(args.checkpoint) / "tara_checkpoint.json").read_bytes()).hexdigest(),
                      checkpoint_verified=True, targets=len(names), sample_ids=[row["sample_id"]],
                      token_length=batch["input_ids"].shape[1],
                      tokenized_input_sha256=hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest(),
                      calibration_samples_used_this_run=0, optimizer_steps=0,
                      optimizer_created=False, rng_unchanged=True,
                      balanced_factors_saved=False, formal_balanced_training_started=False,
                      cached_model_revision=(ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/refs/main").read_text().strip())
        write_json(out / "diagnostics.json", report)
    write_json(out / "run_summary.json", {"status": "passed", "seconds": time.perf_counter() - started,
               "memory": memory.as_dict(), "targets": 96, "rank_components": 768,
               "calibration_samples": 0, "optimizer_steps": 0,
               "full_model_logits_invariance": report["full_model_logits_invariance"],
               "residuals_bitwise_unchanged": report["residuals_bitwise_unchanged"],
               "formal_balanced_training_started": False})
    print("Balancing preparation passed; calibration=0, optimizer steps=0; formal balanced training NOT started.", flush=True)


if __name__ == "__main__":
    main()
