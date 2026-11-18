#!/usr/bin/env python3
"""CPU GSM8K SFT through the public Transformers, TRL and PEFT APIs."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import MemoryMonitor, chat_text, configure_runtime, directory_bytes, gsm8k_subset, load_model, math_prompt, write_json  # noqa: E402


def parse_args(argv=None):
    from efficient_llm.training.peft.presets import PRESETS, preset_settings, validate_tara_paths  # noqa: E402
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--lora_init", choices=("vanilla", "tara"), default="vanilla")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--tara_calibration_samples", type=int, default=256)
    p.add_argument("--tara_damping_c", type=float, default=0.01)
    p.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--output_dir", default="outputs/smoke")
    p.add_argument("--run_name", default="smoke")
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--max_seq_length", type=int, default=384)
    p.add_argument("--train_samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--target_modules", nargs="+", default=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    p.add_argument("--no_gradient_checkpointing", action="store_true")
    p.add_argument("--results_dir", default="outputs/experiments")
    p.add_argument("--formal_run_dir", default=None)
    p.add_argument("--tara_init_checkpoint", default=None)
    p.add_argument("--tara_factor_balance", choices=("none", "per_rank_l2"), default="none")
    preliminary, _ = p.parse_known_args(argv)
    if preliminary.preset:
        p.set_defaults(**preset_settings(preliminary.preset))
    args = p.parse_args(argv)
    validate_tara_paths(args)
    if args.lora_r <= 0:
        p.error("LoRA rank must be positive")
    if args.lora_init == "tara":
        if args.tara_calibration_samples <= 0:
            p.error("TaRA calibration samples must be positive")
        if args.tara_damping_c != 0.01:
            p.error("Original TaRA requires fixed tara_damping_c=0.01")
    if args.tara_init_checkpoint and args.lora_init != "tara":
        p.error("tara_init_checkpoint requires lora_init=tara")
    if args.tara_factor_balance != "none":
        if args.lora_init != "tara" or not args.tara_init_checkpoint:
            p.error("Factor balancing requires lora_init=tara and an existing verified init checkpoint; no calibration fallback")
    if args.formal_run_dir:
        from efficient_llm.core.common import ROOT  # noqa: E402
        formal_root = Path(args.formal_run_dir).resolve()
        if not formal_root.is_relative_to(ROOT / "outputs/tara/formal_v1"):
            p.error("formal_run_dir must be under outputs/tara/formal_v1")
        if args.lora_init == "tara" and not args.tara_init_checkpoint:
            p.error("Formal TaRA training requires a separately verified init checkpoint")
    return args


def build_sft_config(args):
    from trl import SFTConfig
    extra = ({"logging_dir": str(Path(args.formal_run_dir) / "logs"),
              "logging_nan_inf_filter": False} if args.formal_run_dir else {})
    return SFTConfig(
        output_dir=args.output_dir, use_cpu=True,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate, max_steps=args.max_steps,
        max_length=args.max_seq_length, packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=False, fp16=False, optim="adamw_torch", lr_scheduler_type="constant",
        warmup_steps=0, logging_steps=1, save_strategy="no",
        report_to="none", dataloader_pin_memory=False, dataloader_num_workers=0,
        seed=args.seed, data_seed=args.seed, disable_tqdm=True, **extra)


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    configure_runtime(args.threads, args.seed)
    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import DataCollatorForSeq2Seq, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    result_path = results_dir / ("train_" + args.run_name + "_summary.json")
    if (result_path.exists() or Path(args.output_dir).exists()
            or ((args.preset or args.lora_init == "tara") and results_dir.exists())):
        raise FileExistsError("Refusing to overwrite an existing experiment")
    from efficient_llm.training.peft.presets import comparable_settings  # noqa: E402
    write_json(results_dir / ("study_settings_" + args.run_name + ".json"),
               comparable_settings(vars(args)))
    if args.tara_factor_balance != "none":
        from efficient_llm.training.peft.balance_prepare import balance_config_check  # noqa: E402
        write_json(results_dir / "balance_config_check.json", balance_config_check(args))
    start_all = time.perf_counter()
    formal_monitor = None
    with MemoryMonitor() as memory, ExitStack() as stack:
        if args.formal_run_dir:
            from efficient_llm.training.peft.formal_runtime import FormalMonitor  # noqa: E402
            formal_monitor = stack.enter_context(FormalMonitor(args.formal_run_dir, "train"))
            effective = {"cli": vars(args), "sft_config": build_sft_config(args).to_dict()}
            config_path = Path(args.formal_run_dir) / "config.json"
            if config_path.exists():
                planned = json.loads(config_path.read_text())
                if planned["cli"] != effective["cli"] or planned["sft_config"] != effective["sft_config"]:
                    raise ValueError("Actual effective config differs from authorized plan")
            else:
                write_json(config_path, effective)
        model, tokenizer = load_model(args.model_name_or_path)
        modules = {name: mod for name, mod in model.named_modules()
                   if name.rsplit(".", 1)[-1] in args.target_modules}
        counts = Counter(name.rsplit(".", 1)[-1] for name in modules)
        inspection = {"requested_targets": args.target_modules,
                      "hit_counts": {name: counts[name] for name in args.target_modules},
                      "matched_module_count": len(modules),
                      "matched_modules": {n: type(m).__name__ for n, m in modules.items()}}
        write_json(results_dir / ("lora_module_inspection_" + args.run_name + ".json"), inspection)
        if not modules or any(not isinstance(m, torch.nn.Linear) for m in modules.values()):
            raise ValueError("Missing targets or non-linear match; inspect saved module inventory")
        active_targets = [name for name in args.target_modules if counts[name]]
        if args.preset or args.lora_init == "tara":
            from efficient_llm.training.peft.prepare import inventory  # noqa: E402
            structure, covariance_memory = inventory(model, active_targets)
            write_json(results_dir / "preflight_model_structure.json", structure)
            write_json(results_dir / "covariance_memory_estimate.json", covariance_memory)
        ds = gsm8k_subset("train", args.train_samples, args.seed)
        if args.preset or args.lora_init == "tara":
            from efficient_llm.training.peft.prepare import subset_identity  # noqa: E402
            dataset_identity = subset_identity(ds)
            frozen_manifest = Path("outputs/tara/preparation/fixed_gsm8k_256.json")
            if frozen_manifest.exists() and args.train_samples == 256 and args.seed == 3407:
                frozen = json.loads(frozen_manifest.read_text())
                if any(dataset_identity[key] != frozen[key] for key in dataset_identity):
                    raise ValueError("Dataset differs from preparation manifest; no experiment started")
            write_json(results_dir / "training_subset_identity.json", dataset_identity)
        base_parameters = sum(x.numel() for x in model.parameters())
        init_start = time.perf_counter()
        with MemoryMonitor() as init_memory:
            if args.tara_init_checkpoint:
                from efficient_llm.training.peft.checkpoint import load_tara_checkpoint, verify_tara_checkpoint  # noqa: E402
                checkpoint_root = Path(args.tara_init_checkpoint)
                verification = json.loads((checkpoint_root.parent / "init_checkpoint_verified.json").read_text())
                if not verification.get("passed"):
                    raise ValueError("Initialization checkpoint has not passed independent reload verification")
                manifest = verify_tara_checkpoint(checkpoint_root)
                if manifest != verification["checkpoint_manifest"]:
                    raise ValueError("Initialization checkpoint changed since reload verification")
                model = load_tara_checkpoint(model, checkpoint_root, is_trainable=True, restore_rng=True)
            else:
                model = get_peft_model(model, LoraConfig(
                    r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                    target_modules=active_targets, task_type=TaskType.CAUSAL_LM))
            model.config.use_cache = False
            init_report = {"method": args.lora_init,
                           "calibration_seed": 3407 if args.lora_init == "tara" else None,
                           "calibration_sample_ids": [],
                           "damping_c": args.tara_damping_c if args.lora_init == "tara" else None}
            residual_weights = None
            if args.tara_init_checkpoint:
                init_report = {**manifest["metadata"]["initialization_report"],
                               "restored_from": args.tara_init_checkpoint,
                               "calibration_repeated": False}
            if args.tara_factor_balance != "none":
                if manifest["metadata"].get("optimizer_steps") != 0:
                    raise ValueError("Balancing requires a step-0 initialization checkpoint, not trained factors")
                from efficient_llm.training.peft.balance_prepare import apply_balance_before_optimizer  # noqa: E402
                from efficient_llm.training.peft.prepare import make_batches  # noqa: E402
                # Exactly once, after verified restore and BEFORE constructing
                # SFTTrainer or a fresh AdamW. No optimizer state is resumed.
                probe = make_batches(tokenizer, [ds[0]], 128)[0]
                balance_report = apply_balance_before_optimizer(model, probe)
                balance_path = results_dir / "factor_balance.json"
                write_json(balance_path, balance_report)
                init_report["factor_balance"] = {
                    "method": args.tara_factor_balance, "report": str(balance_path),
                    "full_model_logits_invariance": balance_report["full_model_logits_invariance"],
                    "residuals_bitwise_unchanged": balance_report["residuals_bitwise_unchanged"],
                    "applied_before_optimizer": True, "optimizer_state_resumed": False}
                del probe, balance_report
            if args.lora_init == "tara" and not args.tara_init_checkpoint:
                from efficient_llm.training.peft.tara import initialize_tara  # noqa: E402
                calibration = gsm8k_subset("train", args.tara_calibration_samples, 3407)
                calibration_identity = subset_identity(calibration)
                if args.seed == 3407 and args.train_samples == args.tara_calibration_samples:
                    if calibration_identity != dataset_identity:
                        raise ValueError("Training/calibration subset identity mismatch")
                init_report["calibration_subset_identity"] = calibration_identity
                def calibration_batches():
                    for row in calibration:
                        text = chat_text(tokenizer, [
                            {"role": "user", "content": math_prompt(row["question"])},
                            {"role": "assistant", "content": row["answer"]}])
                        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:args.max_seq_length]
                        inputs = torch.tensor([ids], dtype=torch.long)
                        yield {"input_ids": inputs, "attention_mask": torch.ones_like(inputs),
                               "labels": inputs.clone()}
                class CalibrationBatches:
                    def __iter__(self):
                        return calibration_batches()
                init_report["calibration_sample_ids"] = list(calibration["sample_id"])
                init_report["training_calibration_overlap"] = (
                    "same deterministic training subset" if args.seed == 3407 and
                    args.train_samples == args.tara_calibration_samples else
                    "see calibration IDs and training manifest for exact overlap")
                from efficient_llm.training.peft.prepare import block_groups, errors  # noqa: E402
                groups = block_groups(model)
                # A whole-model check is mandatory before entering SFT. Eval disables
                # dropout: stochastic train-mode outputs cannot be exactly preserved.
                probe = next(iter(CalibrationBatches()))
                probe = {key: value[:, :32] for key, value in probe.items()}
                model.eval()
                with torch.no_grad():
                    original_logits = model(**probe).logits.detach().clone()
                init_report["core"] = initialize_tara(
                    model, CalibrationBatches(), target_groups=groups,
                    damping_c=args.tara_damping_c)
                with torch.no_grad():
                    preservation = errors(model(**probe).logits, original_logits)
                init_report["full_model_function_preservation"] = preservation
                if preservation["relative_error"] > 2e-5 or preservation["max_abs_error"] > 2e-3:
                    write_json(results_dir / "failed_function_preservation.json", init_report)
                    raise RuntimeError("TaRA function preservation failed; training not started")
                del original_logits, probe
            if args.lora_init == "tara":
                # Full residual target weights, not deltas: restore before loading adapter.
                residual_weights = {
                    name.removeprefix("base_model.model."): module.base_layer.weight.detach().cpu().contiguous()
                    for name, module in model.named_modules()
                    if hasattr(module, "lora_A") and hasattr(module, "base_layer")}
        init_report.update(seconds=time.perf_counter() - init_start, memory=init_memory.as_dict())
        write_json(results_dir / ("initialization_" + args.run_name + ".json"), init_report)
        model.config.use_cache = False
        diagnostic = None
        if formal_monitor:
            from efficient_llm.training.peft.formal_runtime import run_initial_diagnostic  # noqa: E402
            diagnostic = run_initial_diagnostic(model, tokenizer, ds, args.formal_run_dir, formal_monitor)
        if not args.no_gradient_checkpointing:
            model.enable_input_require_grads()
        trainable, total = model.get_nb_trainable_parameters()
        parameter_info = {"base_parameters": base_parameters, "total_parameters": total,
                          "trainable_parameters": trainable,
                          "trainable_percentage": 100 * trainable / total,
                          "target_modules": active_targets, "target_hit_counts": dict(counts),
                          "r": args.lora_r, "alpha": args.lora_alpha, "dropout": 0.05, "bias": "none"}
        model.print_trainable_parameters()
        lengths, records, manifest = [], [], []
        for row in ds:
            messages = [{"role": "user", "content": math_prompt(row["question"])},
                        {"role": "assistant", "content": row["answer"]}]
            text = chat_text(tokenizer, messages)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            lengths.append(len(ids))
            ids = ids[:args.max_seq_length]
            # Full causal-LM SFT, explicitly including question and answer tokens.
            records.append({"input_ids": ids, "attention_mask": [1]*len(ids), "labels": ids.copy()})
            manifest.append({"sample_id": row["sample_id"], "question": row["question"],
                             "answer": row["answer"], "tokens": lengths[-1]})
        stats = {"samples": len(lengths), "min": min(lengths),
                 "median": float(np.median(lengths)), "p90": float(np.percentile(lengths, 90)),
                 "p95": float(np.percentile(lengths, 95)), "max": max(lengths),
                 "max_seq_length": args.max_seq_length,
                 "over_limit_count": sum(n > args.max_seq_length for n in lengths),
                 "over_limit_ratio": sum(n > args.max_seq_length for n in lengths)/len(lengths),
                 "seed": args.seed, "loss_mask": "full sequence, pad labels -100",
                 "truncation": "right truncation"}
        write_json(results_dir / ("token_length_stats_" + args.run_name + ".json"), stats)
        write_json(results_dir / ("train_manifest_" + args.run_name + ".json"), manifest)
        print("TOKEN_STATS", json.dumps(stats), flush=True)

        class Timings(TrainerCallback):
            def __init__(self):
                self.steps = []
            def on_step_begin(self, a, state, control, **kwargs):
                self.start = time.perf_counter()
            def on_log(self, a, state, control, logs=None, **kwargs):
                if logs and "loss" in logs:
                    item = {"step": state.global_step, "seconds": time.perf_counter()-self.start,
                            **logs}
                    self.steps.append(item)
                    print("STEP", json.dumps(item), flush=True)

        timings = Timings()
        trainer_class = SFTTrainer
        if formal_monitor:
            from efficient_llm.training.peft.formal_runtime import make_guarded_trainer, make_training_callback  # noqa: E402
            trainer_class = make_guarded_trainer(SFTTrainer)
            timings = make_training_callback(TrainerCallback, formal_monitor, args.formal_run_dir,
                                            diagnostic["initial_fixed_batch_loss"])
        config = build_sft_config(args)
        trainer = trainer_class(
            model=model, processing_class=tokenizer, args=config,
            train_dataset=Dataset.from_list(records),
            data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
            callbacks=[timings])
        from importlib.metadata import version
        write_json(results_dir / ("train_" + args.run_name + "_config.json"), {
            "cli": vars(args), "sft_config": config.to_dict(), "lora": parameter_info,
            "dtype": "float32", "optimizer": "torch.optim.AdamW",
            "model_revision": getattr(model.config, "_commit_hash", None),
            "runtime_versions": {name: version(name) for name in
                                 ("torch", "transformers", "peft", "trl", "datasets", "numpy")}})
        before_training = memory.process.memory_info().rss
        start = time.perf_counter()
        print("TRAIN_START rss_bytes=" + str(before_training), flush=True)
        with MemoryMonitor() as training_memory:
            result = trainer.train()
        train_seconds = time.perf_counter()-start
        # Save the adapter, tokenizer and public Trainer state. No private save APIs.
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        if residual_weights is not None:
            from safetensors.torch import save_file
            save_file(residual_weights, str(Path(args.output_dir) / "tara_residual.safetensors"))
            write_json(Path(args.output_dir) / "tara_residual.json", {
                "format_version": 1, "weights": "tara_residual.safetensors",
                "base_model_name_or_path": args.model_name_or_path,
                "base_model_commit": getattr(model.config, "_commit_hash", None),
                "target_modules": sorted(residual_weights),
                "load_order": "load original base; replace target weights; load PEFT adapter"})
        trainer.save_state()
        trainer.save_metrics("train", result.metrics)
    summary = {"status": "completed", "config": vars(args), "model": args.model_name_or_path,
               "parameters": parameter_info, "initialization": init_report,
               "token_lengths": stats, "steps": timings.steps,
               "completed_steps": trainer.state.global_step, "train_seconds": train_seconds,
               "seconds_per_step": train_seconds/trainer.state.global_step,
               "total_wall_seconds": time.perf_counter()-start_all,
               "rss_before_training_bytes": before_training, "memory": memory.as_dict(),
               "training_memory": training_memory.as_dict(),
               "initial_gradient_diagnostic": diagnostic,
               "checkpoint_bytes": directory_bytes(args.output_dir),
               "start_loss": timings.steps[0]["loss"], "final_loss": timings.steps[-1]["loss"],
               "trainer_metrics": result.metrics}
    write_json(result_path, summary)
    print(f"Saved experiment summary: {result_path}", flush=True)


if __name__ == "__main__":
    main()
