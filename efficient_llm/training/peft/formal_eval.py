#!/usr/bin/env python3
"""Three trained adapters on the unchanged frozen GSM8K-32 protocol.

Only explicit vanilla/tara/balanced stages generate benchmark answers.
preflight/check-all/sanity never start a benchmark, training or initialization.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import efficient_llm.core.common as common  # noqa: E402
from efficient_llm.core.common import ROOT, write_json  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_ground_truth  # noqa: E402

PLAN_PATH = ROOT / "outputs/tara/formal_v1/evaluation_plan.json"
DEFAULT_OUTPUT = ROOT / "outputs/tara/formal_v1/evaluation_threeway_v1"
BASE_NAME = "Qwen/Qwen3.5-0.8B"
METHODS = ("vanilla", "tara", "balanced_tara")


def _json(path):
    return json.loads(Path(path).read_text())


def file_record(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def frozen_plan():
    plan = _json(PLAN_PATH)
    if (plan["samples"] != 32 or len(plan["sample_ids"]) != 32 or len(set(plan["sample_ids"])) != 32
            or plan["seed"] != 3407 or plan["threads"] != 4 or plan["max_new_tokens"] != 256
            or plan["prompt_rule"] != common.math_prompt("{question}")
            or plan["extraction_rule"] != EXTRACTION_RULE):
        raise ValueError("Frozen evaluation plan/protocol changed")
    # These resolve existing common.generate behavior; the source plan is NOT edited.
    return {**plan, "truncation_rule": TRUNCATION_RULE, "do_sample": False, "num_beams": 1,
            "device": "cpu", "dtype": "float32", "enable_thinking": False}


def frozen_dataset(plan):
    """Select the explicit ordered IDs; NEVER reshuffle/redraw evaluation data."""
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    ids = plan["sample_ids"]
    if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(dataset) for i in ids):
        raise ValueError("Invalid frozen GSM8K IDs")
    if "sample_id" in dataset.column_names:
        raise ValueError("Unexpected sample_id column in source dataset")
    return dataset.add_column("sample_id", list(range(len(dataset)))).select(ids)


def _cached_base_identity():
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(BASE_NAME, "config.json")
    if not isinstance(config, str):
        raise FileNotFoundError("The existing base model must already be cached inside this project")
    snapshot = Path(config).parent
    if not snapshot.resolve().is_relative_to(ROOT):
        raise ValueError("Base cache is outside this project")
    weight_files = sorted(snapshot.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError("Cached base weights are missing")
    records = {p.name: file_record(p) for p in weight_files}
    return {"name_or_path": BASE_NAME, "cached_revision": snapshot.name,
            "config_sha256": file_record(config)["sha256"], "weight_files": records}, snapshot


def _tokenizer_identity(tokenizer, snapshot):
    files = {name: file_record(snapshot / name) for name in ("tokenizer.json", "tokenizer_config.json")
             if (snapshot / name).is_file()}
    return {"name_or_path": tokenizer.name_or_path, "class": type(tokenizer).__name__,
            "vocab_size": tokenizer.vocab_size, "length": len(tokenizer),
            "special_token_ids": {key: getattr(tokenizer, key) for key in
                                  ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")},
            "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side,
            "cached_files": files}


def _base_generation_config():
    """Cached-base generation config via transformers' own offline fallback.

    The cached base snapshot has no generation_config.json, so loading the model
    makes transformers fall back to config.json with _from_model_config=True.
    Reproduce that exact construction here without loading any weights.
    """
    from transformers import GenerationConfig
    try:
        return GenerationConfig.from_pretrained(BASE_NAME)
    except OSError:
        return GenerationConfig.from_pretrained(
            BASE_NAME, config_file_name="config.json", _from_model_config=True)


def _generation_settings(config):
    """Effective decoding settings, with implicit greedy defaults made explicit.

    transformers>=5 leaves num_beams/num_return_sequences/do_sample as None in the
    model generation config and resolves them to greedy single-sequence decoding.
    The frozen protocol records that effective mode explicitly so the greedy claim
    is auditable; the unmodified model config is still saved separately in
    generation_provenance.json. Library bookkeeping is not a decoding setting.
    """
    settings = {k: v for k, v in config.to_dict().items()
                if k not in {"transformers_version", "_from_model_config", "_commit_hash"}}
    for key, default in (("num_beams", 1), ("num_return_sequences", 1), ("do_sample", False)):
        if settings.get(key) is None:
            settings[key] = default
    return settings


def _prompt_evidence(tokenizer, dataset):
    rows = []
    for row in dataset:
        prompt = common.math_prompt(row["question"])
        chat = common.chat_text(tokenizer, [{"role": "user", "content": prompt}], True)
        ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
        gt = extract_ground_truth(row["answer"])
        if gt is None:
            raise ValueError("Unparseable frozen ground truth")
        rows.append({"sample_id": int(row["sample_id"]), "question": row["question"], "gt": gt,
                     "prompt": prompt, "prompt_tokens": len(ids),
                     "chat_prompt_sha256": hashlib.sha256(chat.encode()).hexdigest(),
                     "input_ids_sha256": _hash(ids)})
    return rows


def shared_protocol(tokenizer, generation_config, dataset, plan, base_identity, snapshot):
    rows = _prompt_evidence(tokenizer, dataset)
    generation = _generation_settings(generation_config)
    if (generation.get("num_beams") != 1 or generation_config.eos_token_id != tokenizer.eos_token_id
            or generation_config.pad_token_id != tokenizer.pad_token_id):
        raise ValueError("Generation beam/EOS/pad settings changed")
    template = tokenizer.chat_template
    template_text = template if isinstance(template, str) else json.dumps(template, sort_keys=True, ensure_ascii=False)
    protocol = {"base_identity": base_identity, "tokenizer_identity": _tokenizer_identity(tokenizer, snapshot),
                "chat_template_sha256": hashlib.sha256(template_text.encode()).hexdigest(),
                "model_generation_config": generation,
                "explicit_generation_kwargs": {"max_new_tokens": 256, "do_sample": False,
                    "temperature": 0., "top_p": 1., "top_k": 0, "pad_token_id": tokenizer.pad_token_id},
                "ordered_sample_ids": [r["sample_id"] for r in rows],
                "prompt_token_counts": [r["prompt_tokens"] for r in rows],
                "seed": plan["seed"], "threads": plan["threads"], "max_new_tokens": 256,
                "device": "cpu", "dtype": "float32", "enable_thinking": False}
    return protocol, rows


def validate_output_root(output_dir, artifacts):
    out = Path(output_dir).resolve()
    evaluation_parent = ROOT / "outputs/tara/formal_v1"
    if not out.is_relative_to(evaluation_parent) or out == evaluation_parent:
        raise ValueError("Evaluation output must be a dedicated directory under outputs/tara/formal_v1")
    for artifact in artifacts.values():
        sources = [str(Path(artifact["adapter_path"]).parent),
                   str(Path(artifact["init_checkpoint"]).parent) if artifact.get("init_checkpoint") else None]
        for source in sources:
            if source and out.is_relative_to(Path(source).resolve()):
                raise ValueError("Evaluation cannot write inside source checkpoint/adapter")
    if out.exists() and not (out / "manifest.json").is_file():
        raise FileExistsError("Existing output without this frozen manifest; use a new directory")
    return out


def preflight(output_dir=DEFAULT_OUTPUT):
    from efficient_llm.training.peft.eval_models import audit_artifacts  # noqa: E402
    plan = frozen_plan()
    artifacts = audit_artifacts()
    out = validate_output_root(output_dir, artifacts)
    dataset = frozen_dataset(plan)
    base_identity, snapshot = _cached_base_identity()
    tokenizer = common.load_tokenizer(BASE_NAME)
    config = _base_generation_config()
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    protocol, rows = shared_protocol(tokenizer, config, dataset, plan, base_identity, snapshot)
    if protocol["ordered_sample_ids"] != plan["sample_ids"]:
        raise ValueError("Frozen ordered sample IDs changed")
    manifest = {"schema_version": 2, "source_plan_path": str(PLAN_PATH),
                "source_plan_sha256": file_record(PLAN_PATH)["sha256"], "plan": plan,
                "rows": rows, "content_sha256": _hash(rows), "shared_protocol": protocol,
                "artifacts": artifacts, "all_three_completed_50_steps": True,
                "dataset_fingerprint": dataset._fingerprint}
    if (out / "manifest.json").exists():
        if _json(out / "manifest.json") != manifest:
            raise ValueError("Frozen manifest/artifacts/protocol drift; refusing mixed evaluation")
    else:
        _write_once(out / "manifest.json", manifest)
    return manifest, dataset, tokenizer, snapshot


def _method(method):
    return "balanced_tara" if method == "balanced" else method


def run(method, output_dir=DEFAULT_OUTPUT):
    """Explicit manual benchmark action; never called by preflight/sanity/check-all."""
    import efficient_llm.evaluation.legacy_gsm8k as eval_gsm8k  # noqa: E402
    from efficient_llm.training.peft.eval_models import load_eval_model  # noqa: E402
    from efficient_llm.training.peft.formal_runtime import FormalMonitor  # noqa: E402
    method = _method(method)
    if method not in METHODS:
        raise ValueError("Unknown method")
    manifest, dataset, _, snapshot = preflight(output_dir)
    root = Path(output_dir).resolve() / method
    if root.exists():
        raise FileExistsError("Refusing to overwrite an existing method evaluation")
    original_load, original_subset = common.load_model, common.gsm8k_subset
    def ordered_subset(split, n, seed=3407):
        if (split, n, seed) != ("test", 32, manifest["plan"]["seed"]):
            raise ValueError("Evaluation attempted a different data selection")
        return dataset
    def audited_load(*args, **kwargs):
        if (not args or args[0] != BASE_NAME or
                kwargs.get("adapter_path") != manifest["artifacts"][method]["adapter_path"]):
            raise ValueError("Underlying evaluator requested a different model/adapter")
        # Avoid recursion: the method builder uses the original common loader.
        common.load_model = original_load
        try:
            model, tokenizer, construction = load_eval_model(method, manifest["artifacts"], BASE_NAME)
        finally:
            common.load_model = audited_load
        protocol, rows = shared_protocol(tokenizer, model.generation_config, dataset,
                                         manifest["plan"], manifest["shared_protocol"]["base_identity"], snapshot)
        if protocol != manifest["shared_protocol"] or rows != manifest["rows"]:
            raise ValueError("Actual loaded generation/tokenizer/prompt settings differ from preflight")
        _write_once(root / "generation_provenance.json", {"shared_protocol": protocol,
                    "construction": construction, "full_model_generation_config": model.generation_config.to_dict()})
        return model, tokenizer
    common.load_model, common.gsm8k_subset = audited_load, ordered_subset
    try:
        with FormalMonitor(root, "evaluation"):
            code = eval_gsm8k.main([
                "--model_name_or_path", BASE_NAME,
                "--adapter_path", manifest["artifacts"][method]["adapter_path"],
                "--output_prefix", str(root / "eval"), "--samples", "32",
                "--seed", str(manifest["plan"]["seed"]), "--threads", str(manifest["plan"]["threads"]),
                "--max_new_tokens", "256"])
            if code:
                raise RuntimeError(f"Evaluation exited {code}")
    finally:
        common.load_model, common.gsm8k_subset = original_load, original_subset


def check_all(output_dir=DEFAULT_OUTPUT):
    from efficient_llm.training.peft.eval_integrity import check_eval_bundles  # noqa: E402
    manifest, _, _, _ = preflight(output_dir)
    bundles = {}
    for method in METHODS:
        root = Path(output_dir) / method
        bundles[method] = {"rows": [json.loads(line) for line in (root / "eval_32.jsonl").read_text().splitlines()],
                           "summary": _json(root / "eval_summary.json"),
                           "provenance": _json(root / "generation_provenance.json")}
        construction = bundles[method]["provenance"]["construction"]
        expected = manifest["artifacts"][method]
        if (Path(construction["trained_adapter_source"]).resolve() != Path(expected["adapter_path"]).resolve()
                or construction["trained_adapter_sha256"] != expected["trained_adapter_sha256"]
                or construction["residual_sha256"] != expected["residual_sha256"]
                or (construction["residual_source"] is None) != (expected["residual_path"] is None)
                or (expected["residual_path"] is not None and
                    Path(construction["residual_source"]).resolve() != Path(expected["residual_path"]).resolve())):
            raise ValueError("Recorded model construction differs from audited trained artifacts")
    result = check_eval_bundles(manifest, bundles)
    _write_once(Path(output_dir) / "three_way_summary.json", result["summary"])
    _write_once(Path(output_dir) / "all_integrity.json", result["integrity"])
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def _release_model():
    gc.collect()
    # Reclaim CPU allocator caches before sequentially loading another 0.8B base.
    import ctypes
    library = ctypes.CDLL(None)
    if hasattr(library, "malloc_trim"):
        library.malloc_trim(0)


def sanity(output_dir=DEFAULT_OUTPUT):
    """No generation: same frozen first input, wrong-vs-correct TaRA logits.

    Models are loaded sequentially, never merged, trained or re-balanced.
    """
    import torch
    from peft import PeftModel
    from efficient_llm.training.peft.eval_models import load_eval_model  # noqa: E402
    from efficient_llm.training.peft.prepare import errors  # noqa: E402
    from efficient_llm.core.common import MemoryMonitor  # noqa: E402
    manifest, dataset, tokenizer, snapshot = preflight(output_dir)
    root = Path(output_dir) / "preparation_sanity"
    if root.exists():
        raise FileExistsError("Sanity output already exists; no overwrite")
    root.mkdir(parents=True)
    common.configure_runtime(manifest["plan"]["threads"], manifest["plan"]["seed"])
    row = manifest["rows"][0]
    chat = common.chat_text(tokenizer, [{"role": "user", "content": row["prompt"]}], True)
    inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False)
    if inputs["input_ids"].shape[1] != row["prompt_tokens"]:
        raise ValueError("Sanity tokenized prompt differs from frozen manifest")
    reports = {}
    start = time.perf_counter()
    with MemoryMonitor() as memory:
        # Intentionally wrong control: bypass common's residual-restoring adapter path.
        wrong_base, wrong_tok = common.load_model(BASE_NAME)
        wrong = PeftModel.from_pretrained(wrong_base, manifest["artifacts"]["tara"]["adapter_path"], is_trainable=False).eval()
        with torch.no_grad():
            wrong_logits = wrong(**inputs).logits.detach().clone()
        if not torch.isfinite(wrong_logits).all():
            raise ValueError("Wrong-control logits are nonfinite")
        del wrong, wrong_base, wrong_tok
        _release_model()
        for method in ("tara", "balanced_tara", "vanilla"):
            model, tok, construction = load_eval_model(method, manifest["artifacts"], BASE_NAME)
            protocol, rows = shared_protocol(tok, model.generation_config, dataset, manifest["plan"],
                                            manifest["shared_protocol"]["base_identity"], snapshot)
            if protocol != manifest["shared_protocol"] or rows != manifest["rows"]:
                raise ValueError(f"{method}: actual model protocol differs from frozen manifest")
            with torch.no_grad():
                logits = model(**inputs).logits
            if not torch.isfinite(logits).all():
                raise ValueError(f"{method}: nonfinite logits")
            evidence = {"loaded": True, "logits_finite": True, "logits_shape": list(logits.shape),
                        "construction": construction, "shared_protocol_matches_manifest": True}
            if method == "tara":
                evidence["without_vs_with_residual"] = errors(wrong_logits, logits)
            reports[method] = evidence
            del model, tok, logits
            _release_model()
    discrepancy = reports["tara"]["without_vs_with_residual"]
    if discrepancy["max_abs_error"] <= 1e-3 or discrepancy["relative_error"] <= 1e-4:
        raise RuntimeError("Residual necessity sanity did not distinguish the two constructions")
    report = {"status": "passed", "sample_id": row["sample_id"], "prompt_tokens": row["prompt_tokens"],
              "same_exact_input": True, "without_vs_with_residual": discrepancy, "models": reports,
              "generation_calls": 0, "benchmark_rows_generated": 0, "optimizer_steps": 0,
              "calibration_calls": 0, "balancing_calls": 0, "memory": memory.as_dict(),
              "seconds": time.perf_counter() - start,
              "formal_benchmark_started": False}
    _write_once(root / "sanity.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "models"}, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "vanilla", "tara", "balanced", "check-all", "sanity"))
    p.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    args = p.parse_args(argv)
    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(ROOT / ".cache/huggingface/datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage == "preflight":
        manifest, _, _, _ = preflight(args.output_dir)
        print(json.dumps({"preflight": "passed", "methods": list(METHODS),
                          "ordered_sample_ids": manifest["plan"]["sample_ids"],
                          "max_new_tokens": 256, "formal_benchmark_started": False}, indent=2), flush=True)
    elif args.stage == "check-all":
        check_all(args.output_dir)
    elif args.stage == "sanity":
        sanity(args.output_dir)
    else:
        run(args.stage, args.output_dir)


if __name__ == "__main__":
    main()
