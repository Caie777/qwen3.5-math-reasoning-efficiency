#!/usr/bin/env python3
"""Authorized formal_v1 planning, 32-example init, and independent reload verification.

Training remains in train.py. Each action is explicit; this script never sweeps
or retries, and never starts the next stage automatically.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import ROOT, MemoryMonitor, configure_runtime, gsm8k_subset, load_model, write_json  # noqa: E402
from efficient_llm.training.peft.formal_runtime import DIAGNOSTIC_DISCLAIMER, FormalMonitor  # noqa: E402

FORMAL = ROOT / "outputs/tara/formal_v1"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def formal_argv(method):
    root = FORMAL / method
    argv = ["--preset", f"tara-study-{method}", "--run_name", f"formal_v1_{method}",
            "--output_dir", str(root / "adapter"), "--results_dir", str(root / "training"),
            "--max_steps", "50", "--train_samples", "256", "--tara_calibration_samples", "32",
            "--formal_run_dir", str(root)]
    if method == "tara":
        argv += ["--tara_init_checkpoint", str(root / "init_checkpoint")]
    return argv


def effective_configs():
    from efficient_llm.training.sft import build_sft_config, parse_args  # noqa: E402
    from efficient_llm.training.peft.presets import validate_study_pair  # noqa: E402
    configs = {}
    for method in ("vanilla", "tara"):
        args = parse_args(formal_argv(method))
        configs[method] = {"cli": vars(args), "sft_config": build_sft_config(args).to_dict(),
                           "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": .05,
                                    "target_modules": args.target_modules},
                           "diagnostic_disclaimer": DIAGNOSTIC_DISCLAIMER,
                           "runtime_versions": {name: version(name) for name in
                                                ("torch", "transformers", "peft", "trl", "datasets", "numpy")}}
    diff = validate_study_pair(configs["vanilla"]["cli"], configs["tara"]["cli"])
    identity = {"output_dir", "logging_dir", "run_name"}
    vs, ts = [configs[m]["sft_config"] for m in ("vanilla", "tara")]
    sft_diff = {k: [vs.get(k), ts.get(k)] for k in vs.keys() | ts.keys()
                if k not in identity and vs.get(k) != ts.get(k)}
    if sft_diff or configs["vanilla"]["lora"] != configs["tara"]["lora"]:
        raise ValueError(f"Training settings differ: {sft_diff}")
    return configs, {"cli_diff": diff, "sft_nonidentity_diff": sft_diff,
                     "tara_calibration_samples": 32, "vanilla_calibration": "not used",
                     "training_samples_both": 256, "status": "passed"}


def plan():
    if FORMAL.exists():
        raise FileExistsError("formal_v1 already exists; no retry/overwrite")
    configs, diff = effective_configs()
    for method, config in configs.items():
        write_json(FORMAL / method / "config.json", config)
    write_json(FORMAL / "config_pair_check.json", diff)
    historical_eval = json.loads((ROOT / "results/lora_eval_summary.json").read_text())
    write_json(FORMAL / "evaluation_plan.json", {
        "samples": historical_eval["config"]["samples"],
        "sample_ids": historical_eval["config"]["sample_ids"],
        "seed": historical_eval["config"]["seed"], "threads": historical_eval["config"]["threads"],
        "max_new_tokens": historical_eval["config"]["max_new_tokens"],
        "prompt_rule": historical_eval["prompt_rule"], "extraction_rule": historical_eval["extraction_rule"],
        "generation": "existing common.generate: greedy, enable_thinking=False",
        "condition": "Only if BOTH runs finish 50 optimizer steps normally; no historical adapter eval"})
    paths = [ROOT / "README.md", *sorted((ROOT / "paper_reproduction").rglob("*.md")),
             *sorted((ROOT / "results").glob("*.json"))]
    write_json(FORMAL / "frozen_files.json", {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    print(json.dumps(diff), flush=True)


def tara_init():
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors.torch import save_file
    from efficient_llm.training.peft.tara import initialize_tara  # noqa: E402
    from efficient_llm.training.peft.checkpoint import save_tara_checkpoint  # noqa: E402
    from efficient_llm.training.peft.prepare import block_groups, errors, make_batches, subset_identity  # noqa: E402
    root = FORMAL / "tara"
    config = json.loads((root / "config.json").read_text())
    cli = config["cli"]
    if cli["tara_calibration_samples"] != 32 or cli["tara_damping_c"] != .01:
        raise ValueError("Only the authorized 32-example, c=.01 initialization may run")
    if (root / "init_checkpoint").exists() or (root / "initialization.json").exists():
        raise FileExistsError("Initialization already exists; calibration rerun forbidden")
    configure_runtime(cli["threads"], cli["seed"])
    start = time.perf_counter()
    with FormalMonitor(root, "calibration") as monitor, MemoryMonitor() as memory:
        model, tokenizer = load_model(cli["model_name_or_path"])
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cli["lora_r"], lora_alpha=cli["lora_alpha"],
                               lora_dropout=.05, bias="none", target_modules=cli["target_modules"],
                               task_type=TaskType.CAUSAL_LM))
        model.eval()
        ds = gsm8k_subset("train", 256, cli["seed"])
        identity = subset_identity(ds)
        frozen = json.loads((ROOT / "outputs/tara/preparation/fixed_gsm8k_256.json").read_text())
        if any(identity[k] != frozen[k] for k in identity):
            raise ValueError("Fixed training subset identity changed")
        calibration = ds.select(range(32))
        calibration_identity = subset_identity(calibration)
        write_json(root / "calibration_metadata.json", {
            **calibration_identity, "dataset": "openai/gsm8k", "split": "train", "seed": cli["seed"],
            "training_subset_identity": identity, "calibration_samples": 32,
            "selection": "first 32 of the existing deterministic 256 training samples",
            "max_sequence_length": cli["max_seq_length"], "batch_size": 1,
            "loss_reduction": "mean causal-LM CE per example, full question and answer tokens",
            "training_overlap": "32/32 calibration examples belong to the same 256-row training subset"})
        class Batches:
            def __len__(self):
                return len(calibration)
            def __iter__(self):
                for row in calibration:
                    yield make_batches(tokenizer, [row], cli["max_seq_length"])[0]
        batches = Batches()
        probe = make_batches(tokenizer, [ds[0]], 32)[0]
        with torch.no_grad():
            expected = model(**probe).logits.detach().clone()
        calibration_started = time.perf_counter()
        report = initialize_tara(model, batches, target_groups=block_groups(model),
                                 damping_c=.01, progress_callback=monitor.progress)
        calibration_seconds = time.perf_counter() - calibration_started
        with torch.no_grad():
            actual = model(**probe).logits
            preservation = errors(actual, expected)
        write_json(root / "function_preservation.json", preservation)
        if preservation["relative_error"] > 2e-5 or preservation["max_abs_error"] > 2e-3:
            raise RuntimeError(f"Full 96-target function preservation failed: {preservation}")
        del actual
        save_file({**probe, "expected_logits": expected}, str(root / "init_reference.safetensors"))
        del expected, probe
        initialization_report = {"method": "tara", "calibration_samples": 32,
                                 "calibration_subset_identity": calibration_identity,
                                 "calibration_seconds": calibration_seconds,
                                 "full_model_function_preservation": preservation, "core": report,
                                 "init_reference_sha256": file_sha256(root / "init_reference.safetensors")}
        write_json(root / "covariance_diagnostics.json", {n: {"cov_x": r["cov_x"], "cov_g": r["cov_g"]}
                   for n, r in report["modules"].items()})
        write_json(root / "factor_norms.json", {n: {k: r[k] for k in
                   ("factor_a_norm", "factor_b_norm", "effective_ba_norm", "residual_norm")}
                   for n, r in report["modules"].items()})
        monitor.emit({"event": "saving_init_checkpoint", "optimizer_steps": 0,
                      "function_preservation": preservation})
        manifest = save_tara_checkpoint(model, tokenizer, root / "init_checkpoint", {
            "cli": cli, "initialization_report": initialization_report,
            "calibration_metadata": calibration_identity, "optimizer_steps": 0,
            "diagnostic_disclaimer": DIAGNOSTIC_DISCLAIMER})
        monitor.emit({"event": "init_checkpoint_saved", "optimizer_steps": 0})
    initialization_report.update(memory=memory.as_dict(),
                                 total_wall_seconds=time.perf_counter() - start)
    write_json(root / "initialization.json", initialization_report)
    write_json(root / "init_checkpoint_manifest.json", manifest)
    print("INIT_SAVED; optimizer steps=0; independent reload verification is required", flush=True)


def verify_init():
    import torch
    from safetensors.torch import load_file
    from efficient_llm.training.peft.checkpoint import load_tara_checkpoint, verify_tara_checkpoint  # noqa: E402
    from efficient_llm.training.peft.prepare import errors  # noqa: E402
    root = FORMAL / "tara"
    if (root / "init_checkpoint_verified.json").exists():
        raise FileExistsError("Already verified; no extra run requested")
    cli = json.loads((root / "config.json").read_text())["cli"]
    configure_runtime(cli["threads"], cli["seed"])
    with FormalMonitor(root, "reload_verification"):
        manifest = verify_tara_checkpoint(root / "init_checkpoint")
        expected_reference_hash = manifest["metadata"]["initialization_report"]["init_reference_sha256"]
        if file_sha256(root / "init_reference.safetensors") != expected_reference_hash:
            raise ValueError("Initialization reference checksum mismatch")
        model, _ = load_model(cli["model_name_or_path"])
        model = load_tara_checkpoint(model, root / "init_checkpoint", is_trainable=True, restore_rng=True)
        model.config.use_cache = False
        model.eval()
        reference = load_file(str(root / "init_reference.safetensors"))
        expected = reference.pop("expected_logits")
        with torch.no_grad():
            discrepancy = errors(model(**reference).logits, expected)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_A" not in n and "lora_B" not in n for n in trainable):
            raise ValueError("Reload did not restore adapter-only trainability")
        passed = discrepancy["relative_error"] <= 2e-5 and discrepancy["max_abs_error"] <= 2e-3
        write_json(root / "init_checkpoint_verified.json", {
            "passed": passed, "errors": discrepancy, "checkpoint_manifest": manifest,
            "trainable_tensor_count": len(trainable), "optimizer_steps": 0,
            "calibration_repeated": False})
        if not passed:
            raise RuntimeError("Initialization checkpoint reload logits do not match")
    print("INIT_RELOAD_VERIFIED; may train directly without recalibration", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "tara-init", "verify-init"))
    stage = p.parse_args().stage
    {"plan": plan, "tara-init": tara_init, "verify-init": verify_init}[stage]()


if __name__ == "__main__":
    main()
