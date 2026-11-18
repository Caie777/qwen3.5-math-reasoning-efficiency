#!/usr/bin/env python3
"""TaRA inventory / bounded two-example, one-target preparation (never formal runs)."""
import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
from pathlib import Path
import time

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import ROOT, MemoryMonitor, chat_text, configure_runtime, gsm8k_subset, load_model, math_prompt, write_json  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def block_key(name):
    parts = name.split(".")
    if "layers" not in parts:
        raise ValueError(f"Target outside a Transformer block: {name}")
    end = parts.index("layers") + 2
    return ".".join(parts[:end])


def block_groups(model, targets=None):
    groups = defaultdict(list)
    for name, module in model.named_modules():
        if targets is None:
            selected = hasattr(module, "lora_A") and hasattr(module, "base_layer")
        else:
            selected = name.rsplit(".", 1)[-1] in targets
        if selected:
            groups[block_key(name)].append(name)
    return list(groups.values())


def inventory(model, targets=TARGETS):
    import torch
    cfg = getattr(model.config, "text_config", model.config)
    matches = {n: m for n, m in model.named_modules() if n.rsplit(".", 1)[-1] in targets}
    if not matches or any(not isinstance(m, torch.nn.Linear) for m in matches.values()):
        raise ValueError("No linear targets, or target suffix matched a non-linear")
    entries = [{"name": n, "class": type(m).__name__, "weight_shape": list(m.weight.shape),
                "dtype": str(m.weight.dtype), "block": block_key(n),
                "covariance_elements": m.in_features**2 + m.out_features**2,
                "covariance_bytes": 4 * (m.in_features**2 + m.out_features**2)}
               for n, m in matches.items()]
    layers = [{"name": n, "class": type(m).__name__,
               "layer_type": getattr(m, "layer_type", None)}
              for n, m in model.named_modules()
              if n.split(".")[-1].isdigit() and n.split(".")[-2:-1] == ["layers"]]
    structure = {"model_class": type(model).__name__, "text_config_class": type(cfg).__name__,
                 "hidden_size": cfg.hidden_size, "intermediate_size": cfg.intermediate_size,
                 "num_hidden_layers": cfg.num_hidden_layers,
                 "configured_layer_types": getattr(cfg, "layer_types", None),
                 "actual_layers": layers, "requested_targets": targets,
                 "target_counts": dict(Counter(n.rsplit(".", 1)[-1] for n in matches)),
                 "matched_module_count": len(matches), "targets": entries}
    grouped = defaultdict(list)
    for e in entries:
        grouped[e["block"]].append(e)
    blocks = [{"block": b, "targets": [e["name"] for e in es],
               "covariance_bytes": sum(e["covariance_bytes"] for e in es)}
              for b, es in grouped.items()]
    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    peak_pair = max(e["covariance_bytes"] for e in entries)
    peak_weight = max(4 * m.weight.numel() for m in matches.values())
    # Deliberately budgeted, not claimed to be exact LAPACK/activation peak RSS.
    workspace_budget = 6 * peak_pair + 8 * peak_weight
    activation_budget = 2 * 1024**3
    framework_budget = 512 * 1024**2
    pending_factor_bytes = sum(4 * 8 * sum(m.weight.shape) for m in matches.values())
    memory = {"dtype": "float32", "bytes_per_element": 4, "modules": entries,
              "model_parameter_bytes": model_bytes,
              "pending_rank8_factor_bytes": pending_factor_bytes,
              "numerical_workspace_budget_bytes": workspace_budget,
              "activation_and_loss_budget_bytes_at_seq384": activation_budget,
              "framework_budget_bytes": framework_budget,
              "estimated_block_strategy_budget_bytes": model_bytes + pending_factor_bytes +
                  max(b["covariance_bytes"] for b in blocks) + workspace_budget + activation_budget + framework_budget,
              "budget_note": "Planning reserves only, not a measured/guaranteed RSS bound. Includes estimated LAPACK temporaries; validate actual full-seq memory after authorization.",
              "estimated_all_target_strategy_budget_bytes": model_bytes + pending_factor_bytes +
                  sum(e["covariance_bytes"] for e in entries) + workspace_budget + activation_budget + framework_budget,
              "all_target_strategy_fits_7_6GiB_planning_budget": model_bytes + pending_factor_bytes +
                  sum(e["covariance_bytes"] for e in entries) + workspace_budget + activation_budget + framework_budget < 7.6 * 1024**3,
              "all_targets_covariance_bytes": sum(e["covariance_bytes"] for e in entries),
              "blocks": blocks,
              "single_module_peak_covariance_bytes": max(e["covariance_bytes"] for e in entries),
              "block_peak_covariance_bytes": max(b["covariance_bytes"] for b in blocks),
              "recommended_grouping": "one Transformer block; stage low-rank factors, install after all groups",
              "full_target_calibration_passes": len(blocks), "samples_per_pass": 256,
              "full_target_sample_forward_backward_count": 256 * len(blocks),
              "single_module_strategy_passes": len(entries),
              "all_target_strategy_passes": 1,
              "caveat": "Covariance storage only, not RSS; model, activations, SVD/eigensolver/solve workspaces add memory. No full calibration run."}
    return structure, memory


def subset_identity(ds):
    rows = [{"sample_id": row["sample_id"], "question": row["question"], "answer": row["answer"]}
            for row in ds]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"sample_ids": [row["sample_id"] for row in rows], "content_sha256": digest}


def fixed_subset_manifest(tokenizer, n=256, seed=3407):
    """Reconstruct historical deterministic selection; cache IDs/content, never resample."""
    ds = gsm8k_subset("train", n, seed)
    rows = [{"sample_id": row["sample_id"], "question": row["question"], "answer": row["answer"]}
            for row in ds]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return ds, {"dataset": "openai/gsm8k", "config": "main", "split": "train", "seed": seed,
                "sample_ids": list(ds["sample_id"]), "samples": rows, "content_sha256": digest,
                "selection": "existing common.gsm8k_subset: shuffle(seed=3407).select(range(256))",
                "historical_full_manifest_available": False,
                "training_calibration_overlap": "same fixed 256 training samples; full overlap",
                "note": "No historical 256-row manifest exists here; reconstructed using unchanged historical helper, not a new sampling rule."}


def make_batches(tokenizer, rows, max_length):
    import torch
    batches = []
    for row in rows:
        text = chat_text(tokenizer, [{"role": "user", "content": math_prompt(row["question"])},
                                    {"role": "assistant", "content": row["answer"]}])
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_length]
        inputs = torch.tensor([ids], dtype=torch.long)
        batches.append({"input_ids": inputs, "attention_mask": torch.ones_like(inputs),
                        "labels": inputs.clone()})
    return batches


def errors(actual, expected):
    import torch
    if actual.shape != expected.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Function preservation requires matching finite tensors")
    diff = actual.float() - expected.float()
    if not torch.isfinite(diff).all():
        raise ValueError("Function preservation difference overflowed")
    return {"max_abs_error": float(diff.abs().max()),
            "relative_error": float(torch.linalg.vector_norm(diff, dtype=torch.float64) /
                                    torch.linalg.vector_norm(expected.float(), dtype=torch.float64).clamp_min(1e-300))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Opt in to <=2 samples, exactly ONE target init, zero optimizer steps")
    p.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--smoke_samples", type=int, choices=(1, 2), default=2)
    p.add_argument("--output_dir", default="outputs/tara/preparation")
    args = p.parse_args()
    out = Path(args.output_dir).resolve()
    if not out.is_relative_to(ROOT / "outputs" / "tara") or out.exists():
        raise ValueError("Preparation requires a NEW directory below outputs/tara")
    if not 2 <= args.max_length <= 128:
        raise ValueError("Preparation smoke length must be in [2,128]")
    configure_runtime(args.threads, 3407)
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from peft.tuners.lora.layer import Linear
    out.mkdir(parents=True)
    with MemoryMonitor() as memory:
        model, tokenizer = load_model(args.model_name_or_path)
        model.config.use_cache = False
        structure, estimate = inventory(model)
        # Required canonical preflight outputs are never overwritten.
        for filename, obj in [("preflight_model_structure.json", structure),
                              ("covariance_memory_estimate.json", estimate)]:
            destination = ROOT / "outputs" / "tara" / filename
            if destination.exists():
                if json.loads(destination.read_text()) != obj:
                    raise FileExistsError(f"Conflicting existing preflight: {destination}")
            else:
                write_json(destination, obj)
        ds, manifest = fixed_subset_manifest(tokenizer)
        write_json(out / "fixed_gsm8k_256.json", manifest)
        write_json(out / "environment.json", {"torch": torch.__version__,
                   "model_commit": getattr(model.config, "_commit_hash", None),
                   "peft_linear_forward": inspect.getsource(Linear.forward),
                   "peft_get_delta_weight": inspect.getsource(Linear.get_delta_weight)})
        if args.smoke:
            from efficient_llm.training.peft.tara import initialize_tara  # noqa: E402
            from efficient_llm.training.peft.diagnostics import gradient_alignment_diagnostics  # noqa: E402
            model = get_peft_model(model, LoraConfig(r=8, lora_alpha=8, lora_dropout=0.05,
                                   bias="none", target_modules=TARGETS, task_type=TaskType.CAUSAL_LM))
            model.eval()
            # Pick the actual maximum dense-SVD work shape, not a README assumption.
            name, layer = max(((n, m) for n, m in model.named_modules() if hasattr(m, "lora_A")
                               and hasattr(m, "base_layer")),
                              key=lambda item: (item[1].base_layer.weight.numel() *
                                                min(item[1].base_layer.weight.shape),
                                                item[1].base_layer.weight.numel()))
            batches = make_batches(tokenizer, ds.select(range(args.smoke_samples)), args.max_length)
            probe = torch.randn(1, 3, layer.base_layer.in_features)
            original_weight = layer.base_layer.weight.detach().clone()
            vanilla = gradient_alignment_diagnostics(model, batches, [name])
            with torch.no_grad():
                y0 = layer(probe).clone()
                logits0 = model(**batches[0]).logits.detach().clone()
            start = time.perf_counter()
            with MemoryMonitor() as init_memory:
                init = initialize_tara(model, batches, [name], group_size=1)
            seconds = time.perf_counter() - start
            with torch.no_grad():
                y1 = layer(probe)
                logits1 = model(**batches[0]).logits
                reconstruction = layer.base_layer.weight + layer.scaling["default"] * (
                    layer.lora_B["default"].weight @ layer.lora_A["default"].weight)
            preservation = {"linear_output": errors(y1, y0),
                            "full_model_logits": errors(logits1, logits0),
                            "weight_reconstruction": errors(reconstruction, original_weight)}
            # Always record evidence before gating subsequent backward diagnostics.
            write_json(out / "function_preservation.json", preservation)
            for what, result in preservation.items():
                if result["relative_error"] > 2e-5 or result["max_abs_error"] > 2e-3:
                    raise RuntimeError(f"Function preservation failed: {what}: {result}; no training allowed")
            del logits0, logits1, reconstruction
            tara = gradient_alignment_diagnostics(model, batches, [name])
            report = {"status": "passed", "scope": "one real target only, whole-model forward logits; NOT full-96-target calibration",
                      "target": name, "weight_shape": list(original_weight.shape),
                      "sample_ids": list(ds["sample_id"][:args.smoke_samples]),
                      "max_length": args.max_length, "optimizer_steps": 0,
                      "token_lengths": [batch["input_ids"].shape[1] for batch in batches],
                      "tokenized_batch_sha256": hashlib.sha256(json.dumps(
                          [batch["input_ids"].tolist() for batch in batches]).encode()).hexdigest(),
                      "initialization_seconds": seconds, "initialization_memory": init_memory.as_dict(),
                      "initialization": init, "function_preservation": preservation,
                      "gradient_alignment": {"vanilla": vanilla, "tara": tara},
                      "formal_experiment_started": False}
            write_json(out / "smoke.json", report)
            observed = init["modules"][name]
            calibration_work = estimate["full_target_sample_forward_backward_count"]
            per_sample = init["calibration_collect_seconds"] / args.smoke_samples
            selected_shape = original_weight.shape
            selected_work = selected_shape[0] * selected_shape[1] * min(selected_shape)
            svd_work_ratio = sum(e["weight_shape"][0] * e["weight_shape"][1] *
                                 min(e["weight_shape"]) for e in structure["targets"]) / selected_work
            cost = {"formal_experiment_started": False,
                    "full_calibration_passes": estimate["full_target_calibration_passes"],
                    "samples_per_pass": 256, "sample_forward_backward_count": calibration_work,
                    "observed_smoke_collection_seconds_per_sample": per_sample,
                    "collection_projection_at_smoke_length_seconds": per_sample * calibration_work,
                    "collection_projection_linear_to_seq384_seconds": per_sample * calibration_work * 384 / args.max_length,
                    "observed_maximum_work_shape_svd_seconds": observed["weighted_svd_seconds"],
                    "all_target_svd_shape_work_projection_seconds": observed["weighted_svd_seconds"] * svd_work_ratio,
                    "all_target_factorization_96x_proxy_seconds": observed["total_seconds"] * len(structure["targets"]),
                    "caveat": "Rough planning proxies only, NOT bounds or a full-run benchmark. Two short examples, one target and one block differ from grouped full-length covariance GEMMs; later-block input-leaf collection shortens backward. Length projection is not necessarily linear. No extra samples/passes/SVD benchmark was run."}
            write_json(out / "calibration_cost_estimate.json", cost)
            print(json.dumps({k: v for k, v in report.items() if k not in ("initialization", "gradient_alignment")}), flush=True)
    write_json(out / "memory.json", memory.as_dict())
    print("TaRA preparation complete; formal experiment not started.", flush=True)


if __name__ == "__main__":
    main()
