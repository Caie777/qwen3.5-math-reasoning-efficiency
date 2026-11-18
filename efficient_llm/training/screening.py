"""Small shared TEST-subset manifests and extraction of existing full raw rows.

No model loading, generation loop, training, or full-verification state. New
predictions are delegated to experiment_evaluation.evaluate_samples by the CLI;
record_existing_eval ONLY copies selected historical predictions and says so.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

import efficient_llm.core.common as common  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_ground_truth  # noqa: E402

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[2]


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def _path(path, *, output=False):
    path = Path(path).resolve()
    _require(path.is_relative_to(ROOT / "outputs" if output else ROOT), "screen path must stay inside this project's outputs" if output else "source path outside project")
    return path


def _file_record(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dataset_rows(dataset):
    split = getattr(dataset, "split", None)
    _require(split is None or str(split) == "test", "screen dataset must be TEST, not TRAIN")
    original = list(dataset)
    _require(original and all(isinstance(row, dict) for row in original), "test dataset must contain row objects")
    has_ids = ["sample_id" in row for row in original]
    _require(all(has_ids) or not any(has_ids), "mixed missing test sample IDs")
    rows = []
    for index, row in enumerate(original):
        sid = _integer(row.get("sample_id", index), "sample_id")
        _require(isinstance(row.get("question"), str) and isinstance(row.get("answer"), str), "question/answer must be strings")
        _require(extract_ground_truth(row["answer"]) is not None, f"invalid ground truth for sample_id={sid}")
        rows.append({**row, "sample_id": sid})
    _require(len({row["sample_id"] for row in rows}) == len(rows), "duplicate test sample IDs")
    canonical = [{key: row[key] for key in ("sample_id", "question", "answer")} for row in rows]
    identity = {"name": "openai/gsm8k", "config": "main", "split": "test", "num_rows": len(rows),
                "fingerprint": getattr(dataset, "_fingerprint", None), "content_sha256": _hash(canonical),
                "ordered_sample_ids": [row["sample_id"] for row in rows]}
    return rows, identity


def _tokenizer_identity(tokenizer):
    template = getattr(tokenizer, "chat_template", None)
    template_text = template if isinstance(template, str) else _json(template)
    result = {"class": type(tokenizer).__name__, "name_or_path": getattr(tokenizer, "name_or_path", None),
              "chat_template_sha256": _text_hash(template_text),
              "special_token_ids": {key: getattr(tokenizer, key, None) for key in
                                    ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")}}
    for key in ("vocab_size", "padding_side", "truncation_side"):
        if hasattr(tokenizer, key):
            result[key] = getattr(tokenizer, key)
    if hasattr(tokenizer, "__len__"):
        result["length"] = len(tokenizer)
    return result


def _manifest(dataset_identity, selected, tokenizer, sampling_seed):
    rows = []
    for source in selected:
        question, gt = source["question"], extract_ground_truth(source["answer"])
        prompt = common.math_prompt(question)
        chat = common.chat_text(tokenizer, [{"role": "user", "content": prompt}], True)
        token_ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
        _require(isinstance(token_ids, (list, tuple)) and token_ids and all(type(i) is int and i >= 0 for i in token_ids), "tokenizer must return a nonempty flat ID list")
        rows.append({"sample_id": source["sample_id"], "question_sha256": _text_hash(question),
                     "gt": gt, "gt_sha256": _text_hash(gt), "prompt_sha256": _text_hash(prompt),
                     "chat_prompt_sha256": _text_hash(chat), "input_ids_sha256": _hash(list(token_ids)),
                     "prompt_tokens": len(token_ids)})
    ids = [row["sample_id"] for row in rows]
    tokenizer_identity = _tokenizer_identity(tokenizer)
    return {"schema_version": 1, "scope": "screen", "expected_rows": len(rows), "samples": len(rows),
            "sampling_seed": sampling_seed, "seed": sampling_seed,
            "dataset": dataset_identity, "ordered_sample_ids": ids, "ordered_sample_ids_sha256": _hash(ids),
            "rows": rows, "content_sha256": _hash(rows), "tokenizer_identity": tokenizer_identity,
            "chat_template_sha256": tokenizer_identity["chat_template_sha256"],
            "prompt_rule": common.math_prompt("{question}"), "extraction_rule": copy.deepcopy(EXTRACTION_RULE),
            "truncation_rule": TRUNCATION_RULE, "max_new_tokens": 256, "enable_thinking": False,
            "device": "cpu", "dtype": "float32",
            "explicit_generation_kwargs": {"max_new_tokens": 256, "do_sample": False,
                "temperature": 0., "top_p": 1., "top_k": 0, "pad_token_id": getattr(tokenizer, "pad_token_id", None)}}


def prepare_screen_manifest(dataset, tokenizer, *, samples=128, sampling_seed=3407, manifest_path=None):
    """Return (adapter-independent manifest, selected rows); never generate.

    With manifest_path, its N/seed/ID order are authoritative even when callers
    pass CLI defaults. All dataset/tokenizer/input evidence is recomputed. New
    manifests are returned in memory; save_screen_manifest publishes explicitly.
    """
    full, dataset_identity = _dataset_rows(dataset)
    by_id = {row["sample_id"]: row for row in full}
    if manifest_path is None:
        count = _integer(samples, "samples", 1)
        seed = _integer(sampling_seed, "sampling_seed")
        _require(count <= len(full), "samples exceeds TEST dataset; truncation is forbidden")
        indices = np.random.default_rng(seed).permutation(len(full))[:count]
        selected = [dict(full[int(index)]) for index in indices]
        return _manifest(dataset_identity, selected, tokenizer, seed), selected
    frozen = _read_json(_path(manifest_path))
    _require(isinstance(frozen, dict) and frozen.get("scope") == "screen", "not a TEST-subset screen manifest")
    count = _integer(frozen.get("expected_rows"), "manifest expected_rows", 1)
    seed = _integer(frozen.get("sampling_seed"), "manifest sampling_seed")
    ids = frozen.get("ordered_sample_ids")
    _require(isinstance(ids, list) and len(ids) == count and all(type(i) is int and i in by_id for i in ids)
             and len(set(ids)) == count, "manifest IDs are missing, duplicate, or unknown")
    selected = [dict(by_id[sid]) for sid in ids]
    expected = _manifest(dataset_identity, selected, tokenizer, seed)
    _require(_json(frozen) == _json(expected), "shared screen manifest differs from dataset/tokenizer/protocol")
    return frozen, selected


def save_screen_manifest(manifest, path):
    """Exclusive publication, or exact-content reuse without rewriting bytes."""
    from efficient_llm.training.evaluation_runner import _atomic_json  # noqa: E402
    path = _path(path, output=True)
    _require(isinstance(manifest, dict) and manifest.get("scope") == "screen", "not a screen manifest")
    _json(manifest)
    if path.exists():
        _require(path.is_file() and not path.is_symlink() and _json(_read_json(path)) == _json(manifest), "existing subset manifest conflicts")
        return manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, manifest)
    return manifest


def _frozen_selection(manifest, selected_rows):
    _require(isinstance(manifest, dict) and manifest.get("scope") == "screen", "not a screen manifest")
    frozen = manifest.get("rows")
    ids = manifest.get("ordered_sample_ids")
    _require(isinstance(frozen, list) and isinstance(ids, list) and ids and len(ids) == len(set(ids))
             and len(frozen) == len(ids) == manifest.get("expected_rows")
             and [row.get("sample_id") for row in frozen] == ids and manifest.get("content_sha256") == _hash(frozen),
             "screen manifest rows/order/content are inconsistent")
    _require(manifest.get("max_new_tokens") == 256 and manifest.get("enable_thinking") is False
             and manifest.get("prompt_rule") == common.math_prompt("{question}")
             and manifest.get("extraction_rule") == EXTRACTION_RULE and manifest.get("truncation_rule") == TRUNCATION_RULE,
             "screen manifest protocol changed")
    selected = list(selected_rows)
    _require([row.get("sample_id") for row in selected] == ids, "selected source IDs differ from shared subset order")
    for row, expected in zip(selected, frozen):
        _require(_text_hash(row["question"]) == expected["question_sha256"]
                 and extract_ground_truth(row["answer"]) == expected["gt"]
                 and _text_hash(common.math_prompt(row["question"])) == expected["prompt_sha256"],
                 f"selected source q/GT/prompt mismatch for sample_id={row['sample_id']}")
    return selected, {row["sample_id"]: row for row in frozen}


def _compare_known(actual, expected, location, checked):
    """Compare the overlapping known evidence, not incompatible whole sidecars."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in actual.keys() & expected.keys():
            _compare_known(actual[key], expected[key], f"{location}.{key}", checked)
    else:
        _require(_json(actual) == _json(expected), f"source known protocol conflict: {location}")
        checked.append(location)


def _companion_documents(source):
    candidates = [source.parent / "summary.json", source.parent / "eval_summary.json",
                  source.with_name(source.stem + "_summary.json"), source.parent / "provenance.json",
                  source.parent / "generation_provenance.json", source.parent / "manifest.json",
                  source.parent.parent / "manifest.json"]
    found, seen = [], set()
    for candidate in candidates:
        path = _path(candidate)
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        value = _read_json(path)
        _require(isinstance(value, dict), f"source companion is not an object: {path}")
        found.append((path, value))
    return found


def _source_evidence(source, source_rows, source_original, manifest, companions, stats, source_record):
    checked, models, protocols, generation_configs = [], [], set(), []
    methods = {row.get("method") for row in source_rows if row.get("method") is not None}
    _require(len(methods) <= 1 and all(isinstance(value, str) and value for value in methods), "source full rows mix or invalidate methods")
    if any("method" in row for row in source_rows):
        _require(all(row.get("method") in methods for row in source_rows), "source full rows have inconsistent method fields")
    for row in source_rows:
        if row.get("protocol_sha256") is not None:
            protocols.add(row["protocol_sha256"])
    _require(len(protocols) <= 1, "source full rows mix protocol hashes")
    source_map = {row["sample_id"]: row for row in source_rows}
    subset_frozen = {row["sample_id"]: row for row in manifest["rows"]}
    fixed = {key: manifest[key] for key in ("prompt_rule", "extraction_rule", "truncation_rule", "max_new_tokens",
             "enable_thinking", "device", "dtype", "chat_template_sha256", "explicit_generation_kwargs", "tokenizer_identity")}
    construction = None
    for path, document in companions:
        views = [document]
        if isinstance(document.get("shared_protocol"), dict):
            views.append(document["shared_protocol"])
        if isinstance(document.get("config"), dict):
            views.append(document["config"])
        for view in views:
            _compare_known(view, fixed, str(path), checked)
            if isinstance(view.get("dataset"), dict):
                _compare_known(view["dataset"], manifest["dataset"], f"{path}.dataset", checked)
            elif "dataset" in view:
                _require(view["dataset"] == "openai/gsm8k", "source known dataset conflict")
            if "split" in view:
                _require(view["split"] == "test", "source companion is not TEST")
            if "method" in view:
                _require(isinstance(view["method"], str) and view["method"], "invalid source companion method")
                if methods:
                    _require(view["method"] in methods, "source method conflicts with companion")
                else:
                    methods.add(view["method"])
            generation = view.get("model_generation_config")
            if isinstance(generation, dict):
                generation_configs.append({key: value for key, value in generation.items()
                    if key not in {"_from_model_config", "transformers_version", "_commit_hash"}})
                _compare_known(generation, {"num_beams": 1, "num_return_sequences": 1,
                    "pad_token_id": manifest["explicit_generation_kwargs"]["pad_token_id"],
                    "eos_token_id": manifest["tokenizer_identity"]["special_token_ids"]["eos_token_id"]},
                    f"{path}.model_generation_config", checked)
            if view.get("protocol_sha256") is not None:
                protocols.add(view["protocol_sha256"])
        if isinstance(document.get("construction"), dict):
            if construction is not None:
                _require(_json(construction) == _json(document["construction"]), "source construction sidecars disagree")
            construction = copy.deepcopy(document["construction"])
        for key in ("model_identity", "base_identity", "model_name_or_path", "model"):
            if key in document:
                models.append({"field": key, "value": copy.deepcopy(document[key]), "companion": str(path)})
        if isinstance(document.get("rows"), list):
            for frozen in document["rows"]:
                if isinstance(frozen, dict) and frozen.get("sample_id") in source_map:
                    row = source_map[frozen["sample_id"]]
                    evidence = {"question_sha256": _text_hash(row["question"]), "gt": row["gt"],
                                "gt_sha256": _text_hash(row["gt"]), "prompt_sha256": row["prompt_sha256"],
                                "prompt_tokens": row["prompt_tokens"]}
                    if row["sample_id"] in subset_frozen:
                        selected = subset_frozen[row["sample_id"]]
                        evidence.update({key: selected[key] for key in ("chat_prompt_sha256", "input_ids_sha256")})
                    _compare_known(frozen, evidence, f"{path}.row[{row['sample_id']}]", checked)
        if "total" in document and "correct" in document:
            for key, expected in stats.items():
                if key not in document:
                    continue  # Old summaries do not have generation_seconds.
                actual = document[key]
                counts = {"correct", "total", "limit_hit", "possible_truncation", "output_tokens", "total_generated_tokens"}
                valid = ((type(actual) is int and actual == expected) if key in counts else
                         (type(actual) in (int, float) and math.isfinite(actual)
                          and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)))
                _require(valid, f"source companion summary/raw mismatch: {key}")
            source_ids = document.get("sample_ids", document.get("config", {}).get("sample_ids"))
            if source_ids is not None:
                _require(len(source_ids) == len(source_map) and set(source_ids) == set(source_map), "source companion IDs disagree")
            if "raw_sha256" in document:
                _require(document["raw_sha256"] == _hash(source_original), "source companion raw content hash mismatch")
    _require(len(protocols) <= 1, "source companion/raw protocol hashes conflict")
    known_generation = {}
    for generation in generation_configs:
        _compare_known(generation, known_generation, "source generation sidecars", checked)
        known_generation.update(generation)
    return {"source_jsonl": source_record, "source_method": next(iter(methods), None),
            "source_protocol_sha256": next(iter(protocols), None), "source_construction": construction,
            "source_model_evidence": models, "source_model_generation_config": known_generation or None,
            "companions": [_file_record(path) for path, _ in companions],
            "known_protocol_fields_checked": sorted(set(checked)),
            "origin": "historical existing-eval predictions, NOT the target experiment adapter",
            "generation_calls_this_recording": 0, "source_full_rows": len(source_rows)}


def _cache_prefix_complete(path, expected_rows):
    if not path.exists():
        return False
    _require(path.is_file(), "screen cache raw must be a regular file")
    lines = path.read_bytes().splitlines(keepends=True)
    count, fragment = 0, False
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            _require(index == len(lines) - 1 and not line.endswith(b"\n"), "screen cache has corrupt complete JSON row")
            fragment = True
            break
        _require(count < len(expected_rows) and _json(row) == _json(expected_rows[count]),
                 "screen cache complete prefix conflicts with known source subset")
        count += 1
    return count == len(expected_rows) and not fragment


def _publish_rows(path, rows, *, replace=False):
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _check_cached_summary(summary, expected_rows, requested, output_jsonl):
    from efficient_llm.training.evaluation_runner import check_evaluation_rows  # noqa: E402
    _require(isinstance(summary, dict), "screen cache summary must be an object")
    check_evaluation_rows(expected_rows, summary)
    _require(_json(summary.get("context", {}).get("screen_manifest")) ==
             _json(requested["context"]["screen_manifest"]), "completed screen manifest conflicts")
    _require(summary.get("jsonl_path") == str(output_jsonl), "completed screen cache path conflicts")
    old = summary.get("existing_eval")
    new = requested["existing_eval"]
    _require(isinstance(old, dict) and _json(old) ==
             _json(summary.get("context", {}).get("provenance", {}).get("source_existing_eval")),
             "completed screen source evidence is inconsistent")
    # Source bytes, model and decoding evidence bind predictions. Incidental
    # companion annotations/check ordering and caller namespace notes do not.
    for key in ("source_jsonl", "source_method", "source_protocol_sha256", "source_construction",
                "source_model_evidence", "source_model_generation_config"):
        _require(_json(old.get(key)) == _json(new.get(key)), "completed screen extraction conflicts with requested source/subset")


def record_existing_eval(existing_eval, manifest, selected_rows, output_jsonl, summary_path, *, dataset=None, provenance=None):
    """Extract a complete source's same ordered subset, without generation.

    Companion files are optional. Present evidence must agree; missing source
    tokenizer/generation evidence is explicitly limited, never attributed to a
    target adapter merely because its directory is used as an output namespace.
    Repeating the same completed extraction validates/returns it without writes.
    Missing copy files and a matching interrupted raw prefix are reconstructed
    directly from the known source, without generation, locks or state files.
    """
    from efficient_llm.training.evaluation_runner import summarize_rows, check_evaluation_rows, _atomic_json  # noqa: E402
    selected, frozen = _frozen_selection(manifest, selected_rows)
    source = _path(existing_eval)
    output_jsonl, summary_path = _path(output_jsonl, output=True), _path(summary_path, output=True)
    _require(source.is_file() and len({source, output_jsonl, summary_path}) == 3, "source/raw/summary paths must be distinct regular files")
    raw_bytes = source.read_bytes()
    _require(bool(raw_bytes.strip()), "existing source JSONL is empty")
    source_original = [json.loads(line) for line in raw_bytes.splitlines() if line.strip()]
    _require(source_original and all(isinstance(row, dict) for row in source_original), "source JSONL rows must be objects")
    ids = [row.get("sample_id") for row in source_original]
    _require(all(type(sid) is int and sid >= 0 for sid in ids) and len(set(ids)) == len(ids), "source duplicate/invalid sample IDs")
    full_info = manifest["dataset"]
    _require(len(ids) == full_info["num_rows"] and set(ids) == set(full_info["ordered_sample_ids"]), "existing source is not complete TEST dataset")
    expected_full = None
    if dataset is not None:
        full, actual_identity = _dataset_rows(dataset)
        _require(_json(actual_identity) == _json(full_info), "existing source dataset differs from screen manifest")
        expected_full = {row["sample_id"]: row for row in full}
    normalized, derived = [], set()
    for original in source_original:
        row = copy.deepcopy(original)
        sid = row["sample_id"]
        if expected_full is not None:
            expected = expected_full[sid]
            _require(row.get("question") == expected["question"] and row.get("gt") == extract_ground_truth(expected["answer"]), f"source q/GT mismatch for sample_id={sid}")
        prompt_hash = _text_hash(common.math_prompt(row["question"]))
        if "prompt_sha256" not in row:
            row["prompt_sha256"] = prompt_hash
            derived.add("prompt_sha256 derived from raw question; not originally recorded")
        _require(row["prompt_sha256"] == prompt_hash, f"source prompt hash conflict for sample_id={sid}")
        if "question_sha256" in row:
            _require(row["question_sha256"] == _text_hash(row["question"]), "source question hash conflict")
        normalized.append(row)
    # Also checks extraction, positive tokens/latency and truncation for all rows.
    stats = summarize_rows(normalized, max_new_tokens=256)
    source_map = {row["sample_id"]: row for row in normalized}
    output_rows = []
    for source_row in selected:
        sid = source_row["sample_id"]
        row, expected = source_map[sid], frozen[sid]
        _require(row["question"] == source_row["question"] and row["gt"] == expected["gt"]
                 and row["prompt_tokens"] == expected["prompt_tokens"], f"source selected q/GT/prompt count mismatch for sample_id={sid}")
        for field in ("chat_prompt_sha256", "input_ids_sha256"):
            if field in row:
                _require(row[field] == expected[field], f"source selected {field} mismatch")
        output_rows.append(copy.deepcopy(row))
    companions = _companion_documents(source)
    _require(all(path not in (output_jsonl, summary_path) for path, _ in companions), "cannot overwrite historical companions")
    source_record = {"path": str(source), "sha256": hashlib.sha256(raw_bytes).hexdigest(), "bytes": len(raw_bytes)}
    evidence = _source_evidence(source, normalized, source_original, manifest, companions, stats, source_record)
    limitations = list(sorted(derived))
    if not companions:
        limitations.append("No companion files found; only raw rows, dataset and subset prompt evidence are available.")
    if not evidence["source_model_generation_config"] or not any("explicit_generation_kwargs" in field for field in evidence["known_protocol_fields_checked"]):
        limitations.append("Source decoding protocol is only partially recorded; missing evidence is not assumed to prove greedy settings.")
    if expected_full is None:
        limitations.append("Full source q/GT source matching is limited to selected IDs because dataset was not supplied.")
    token_evidence = all(all(field in row or any(
        f".row[{row['sample_id']}].{field}" in checked for checked in evidence["known_protocol_fields_checked"])
        for field in ("chat_prompt_sha256", "input_ids_sha256")) for row in output_rows)
    evidence["selected_tokenization_evidence_checked"] = token_evidence
    if not token_evidence:
        limitations.append("Historical rows/companions lack chat/input-ID hashes; selected prompt counts and ordinary prompt hashes were checked, not fabricated tokenization evidence.")
    evidence["limitations"] = limitations
    context = {"phase": "screen", "dataset_split": "test", "sample_ids": list(manifest["ordered_sample_ids"]),
               "screen_manifest": copy.deepcopy(manifest), "data_hash": manifest["content_sha256"],
               "sampling_seed": manifest["sampling_seed"],
               "provenance": {"source_existing_eval": evidence, "recording_context": copy.deepcopy(provenance or {})}}
    summary = {**summarize_rows(output_rows, max_new_tokens=256),
               "config": {"phase": "screen", "dataset": "openai/gsm8k", "split": "test",
                          "sample_ids": list(manifest["ordered_sample_ids"]), "max_new_tokens": 256},
               "context": context, "data_hash": manifest["content_sha256"],
               "prompt_rule": common.math_prompt("{question}"), "extraction_rule": copy.deepcopy(EXTRACTION_RULE),
               "truncation_rule": TRUNCATION_RULE, "jsonl_path": str(output_jsonl), "raw_sha256": _hash(output_rows),
               "existing_eval": evidence, "prediction_source": "existing_eval",
               "generation_calls_this_recording": 0}
    summary["integrity"] = check_evaluation_rows(output_rows, summary)
    # This is a deterministic copy cache, not generation resume: the complete
    # source already gives every expected row, so missing files/halfline tails
    # can be inferred after validating every complete cached prefix row.
    complete = _cache_prefix_complete(output_jsonl, output_rows)
    current = None
    if summary_path.exists():
        _require(summary_path.is_file(), "screen cache summary must be a regular file")
        current = _read_json(summary_path)
        _check_cached_summary(current, output_rows, summary, output_jsonl)
    if complete and current is not None:
        return current  # Truly completed repeats do not write either file.
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not complete:
        _publish_rows(output_jsonl, output_rows, replace=output_jsonl.exists())
    if current is not None:
        return current  # Rebuilt missing/partial raw; preserve the proven summary.
    _atomic_json(summary_path, summary)
    return summary
