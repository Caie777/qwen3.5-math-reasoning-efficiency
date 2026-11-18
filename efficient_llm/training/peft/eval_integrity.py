"""Pure-data, fail-closed integrity checks for three frozen GSM8K eval bundles.

No filesystem, model loading, generation, calibration, balancing or training.
Artifact hashes are compared as supplied data, not recomputed from disk here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_prediction, normalize_number  # noqa: E402

METHODS = ("vanilla", "tara", "balanced_tara")
SHARED_PROTOCOL_FIELDS = (
    "base_identity", "tokenizer_identity", "chat_template_sha256",
    "model_generation_config", "explicit_generation_kwargs", "ordered_sample_ids",
    "prompt_token_counts", "seed", "threads", "max_new_tokens", "device", "dtype",
    "enable_thinking",
)
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class EvalIntegrityError(ValueError):
    """Actionable integrity failure, with optional method/sample/field context."""

    def __init__(self, reason, *, method=None, sample_id=None, field=None):
        self.reason, self.method, self.sample_id, self.field = reason, method, sample_id, field
        context = ", ".join(f"{key}={value}" for key, value in
                            (("method", method), ("sample_id", sample_id), ("field", field))
                            if value is not None)
        super().__init__(f"{context}: {reason}" if context else reason)


def _require(condition, reason, **context):
    if not condition:
        raise EvalIntegrityError(reason, **context)


def _integer(value, *, positive=False):
    return isinstance(value, int) and not isinstance(value, bool) and (value > 0 if positive else value >= 0)


def _finite(value, *, positive=False):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and (value > 0 if positive else value >= 0)
    except OverflowError:
        return False


def _hash(value):
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _json(value, **context):
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvalIntegrityError("not_finite_json_data", **context) from exc


def manifest_rows_sha256(rows):
    """Frozen content digest: UTF-8 json.dumps(rows, sort_keys=True, ensure_ascii=False)."""
    return hashlib.sha256(_json(rows).encode("utf-8")).hexdigest()


def _equal(actual, expected, reason, **context):
    _require(_json(actual, **context) == _json(expected, **context), reason, **context)


def _close(actual, expected, reason, *, rel_tol=1e-9, abs_tol=1e-9, **context):
    _require(_finite(actual) and math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
             reason, **context)


def _check_manifest(manifest):
    _require(isinstance(manifest, dict), "manifest_must_be_object")
    rows, plan = manifest.get("rows"), manifest.get("plan")
    _require(isinstance(rows, list) and len(rows) == 32, "manifest_requires_32_rows")
    _require(isinstance(plan, dict), "manifest_plan_missing")
    for field, expected in (("samples", 32), ("seed", 3407), ("threads", 4), ("max_new_tokens", 256)):
        _require(_integer(plan.get(field), positive=True) and plan[field] == expected,
                 "frozen_plan_mismatch", field=field)
    _equal(plan.get("extraction_rule"), EXTRACTION_RULE, "extraction_rule_not_current_frozen_rule",
           field="plan.extraction_rule")
    if "truncation_rule" in plan:
        _equal(plan["truncation_rule"], TRUNCATION_RULE, "truncation_rule_mismatch", field="plan.truncation_rule")
    for field, expected in (("do_sample", False), ("num_beams", 1), ("device", "cpu"),
                            ("dtype", "float32"), ("enable_thinking", False)):
        if field in plan:
            _equal(plan[field], expected, "frozen_plan_mismatch", field=field)
    rule = plan.get("prompt_rule")
    _require(isinstance(rule, str) and "{question}" in rule, "prompt_rule_requires_question_placeholder")
    ids = []
    for row in rows:
        _require(isinstance(row, dict), "manifest_row_must_be_object")
        sid = row.get("sample_id")
        _require(_integer(sid), "invalid_sample_id", sample_id=sid)
        ids.append(sid)
        _require(isinstance(row.get("question"), str) and bool(row["question"]), "invalid_question", sample_id=sid)
        gt = row.get("gt")
        _require(isinstance(gt, str) and normalize_number(gt) == gt, "noncanonical_frozen_gt", sample_id=sid)
        _equal(row.get("prompt"), rule.replace("{question}", row["question"]),
               "manifest_prompt_rule_mismatch", sample_id=sid, field="prompt")
        if "prompt_tokens" in row:
            _require(_integer(row["prompt_tokens"], positive=True), "invalid_frozen_prompt_tokens", sample_id=sid)
        for field in ("chat_prompt_sha256", "input_ids_sha256"):
            if field in row:
                _require(_hash(row[field]), "invalid_frozen_prompt_hash", sample_id=sid, field=field)
    _require(len(set(ids)) == 32, "duplicate_manifest_ids")
    _equal(plan.get("sample_ids"), ids, "manifest_plan_order_mismatch", field="sample_ids")
    _require(_hash(manifest.get("content_sha256")), "invalid_manifest_content_sha256")
    _equal(manifest["content_sha256"], manifest_rows_sha256(rows), "manifest_content_hash_mismatch")
    return rows, plan, ids


def _protocol(provenance, method, ids, counts, plan):
    context = {"method": method}
    _require(isinstance(provenance, dict), "provenance_missing", **context)
    protocol = provenance.get("shared_protocol")
    _require(isinstance(protocol, dict), "shared_protocol_missing", **context)
    for field in SHARED_PROTOCOL_FIELDS:
        _require(field in protocol, "shared_protocol_field_missing", field=field, **context)
    for field in ("base_identity", "tokenizer_identity"):
        _require(isinstance(protocol[field], (str, dict)) and bool(protocol[field]),
                 "empty_protocol_identity", field=field, **context)
    _require(_hash(protocol["chat_template_sha256"]), "invalid_chat_template_hash", **context)
    _equal(protocol["ordered_sample_ids"], ids, "protocol_sample_order_mismatch", **context)
    _equal(protocol["prompt_token_counts"], counts, "protocol_prompt_counts_mismatch", **context)
    for field, expected in (("seed", 3407), ("threads", 4), ("max_new_tokens", 256),
                            ("device", "cpu"), ("dtype", "float32"), ("enable_thinking", False)):
        _equal(protocol[field], expected, "protocol_frozen_setting_mismatch", field=field, **context)
    config, kwargs = protocol["model_generation_config"], protocol["explicit_generation_kwargs"]
    _require(isinstance(config, dict) and isinstance(kwargs, dict), "generation_settings_must_be_objects", **context)
    _equal(kwargs.get("do_sample"), False, "generation_must_explicitly_disable_sampling", **context)
    _equal(kwargs.get("max_new_tokens"), plan["max_new_tokens"], "generation_limit_mismatch", **context)
    for field, expected in (("temperature", 0), ("top_p", 1), ("top_k", 0)):
        actual = kwargs.get(field)
        _require(_finite(actual) and actual == expected, "explicit_generation_frozen_setting_mismatch",
                 field=field, **context)
    pad = kwargs.get("pad_token_id")
    _require(_integer(pad) and _integer(config.get("pad_token_id")) and config["pad_token_id"] == pad,
             "generation_padding_id_mismatch", **context)
    _equal(config.get("num_beams"), 1, "model_generation_num_beams_not_one", **context)
    for field, expected in (("num_beams", 1), ("num_return_sequences", 1)):
        _equal(kwargs.get(field, config.get(field, 1)), expected, "generation_not_greedy_single_sequence",
               field=field, **context)
    for field in ("penalty_alpha", "constraints", "force_words_ids"):
        value = kwargs.get(field, config.get(field))
        _require(value is None or (field == "penalty_alpha" and value == 0),
                 "generation_not_plain_greedy", field=field, **context)
    return {field: protocol[field] for field in SHARED_PROTOCOL_FIELDS}


def _construction(provenance, method):
    value = provenance.get("construction")
    _require(isinstance(value, dict), "construction_missing", method=method)
    _equal(value.get("method"), method, "construction_method_mismatch", method=method)
    for field in ("trained_adapter_source", "load_order"):
        _require(isinstance(value.get(field), (str, list)) and bool(value[field]),
                 "construction_field_missing", method=method, field=field)
    _require(isinstance(value["trained_adapter_source"], str), "trained_source_must_be_string", method=method)
    expected_order = (["load original base", "attach trained vanilla adapter", "eval"] if method == "vanilla" else
                      ["load original base", "restore canonical TaRA residual", "attach trained adapter", "eval"])
    _equal(value["load_order"], expected_order, "incorrect_recorded_model_construction_order", method=method)
    segments = re.split(r"[/\\]", value["trained_adapter_source"].lower())
    _require(not set(segments).intersection({"init_checkpoint", "initial_adapter", "init_adapter", "step0", "checkpoint-0"}),
             "initial_adapter_source_used_as_trained", method=method)
    _require(_integer(value.get("training_global_step"), positive=True)
             and value["training_global_step"] == 50, "adapter_requires_50_training_steps", method=method)
    for field in ("trained_adapter_sha256", "canonical_tara_initial_adapter_sha256"):
        _require(_hash(value.get(field)), "invalid_adapter_hash", method=method, field=field)
    canonical = value["canonical_tara_initial_adapter_sha256"]
    _require(value["trained_adapter_sha256"] != canonical, "canonical_initial_adapter_used_as_trained", method=method)
    initial = value.get("initial_adapter_sha256")
    if method != "vanilla":
        _equal(initial, canonical, "tara_initial_adapter_fingerprint_mismatch", method=method)
    elif initial is not None:
        _require(_hash(initial) and initial != value["trained_adapter_sha256"],
                 "invalid_vanilla_initial_adapter_fingerprint", method=method)
    if method == "vanilla":
        _require(value.get("residual_source") is None and value.get("residual_sha256") is None,
                 "vanilla_must_not_use_tara_residual", method=method)
    else:
        _require(isinstance(value.get("residual_source"), str) and bool(value["residual_source"])
                 and _hash(value.get("residual_sha256")), "tara_residual_missing", method=method)
    return value


def check_eval_bundles(manifest, bundles):
    """Check all three 32-row bundles and return recomputed summaries + receipt.

    Errors raise EvalIntegrityError rather than returning a partial success.
    Only declared shared protocol fields are compared: construction and other
    provenance metadata intentionally differ. Inputs are never modified.
    """
    frozen, plan, ids = _check_manifest(manifest)
    _require(isinstance(bundles, dict) and set(bundles) == set(METHODS), "exactly_three_method_bundles_required")
    results, protocols, constructions = {}, {}, {}
    for method in METHODS:
        bundle = bundles[method]
        _require(isinstance(bundle, dict), "bundle_must_be_object", method=method)
        rows, summary = bundle.get("rows"), bundle.get("summary")
        _require(isinstance(rows, list) and len(rows) == 32, "bundle_requires_32_rows", method=method)
        _require(isinstance(summary, dict), "summary_missing", method=method)
        raw_ids = [row.get("sample_id") if isinstance(row, dict) else None for row in rows]
        _equal(raw_ids, ids, "raw_sample_ids_not_unique_frozen_order", method=method)
        counts, seconds, generated, correct, limits = [], [], [], 0, 0
        for expected, row in zip(frozen, rows):
            sid = expected["sample_id"]
            context = {"method": method, "sample_id": sid}
            for field in ("question", "gt"):
                _equal(row.get(field), expected[field], "raw_frozen_content_mismatch", field=field, **context)
            if "prompt" in row:
                _equal(row["prompt"], expected["prompt"], "raw_prompt_mismatch", **context)
            _require(isinstance(row.get("text"), str), "raw_text_missing", **context)
            prediction = extract_prediction(row["text"])
            _require("pred" in row, "raw_prediction_field_missing", **context)
            _equal(row["pred"], prediction, "prediction_not_reextracted_from_raw_text", **context)
            is_correct = prediction is not None and prediction == expected["gt"]
            _require(type(row.get("correct")) is bool and row["correct"] is is_correct,
                     "correctness_not_recomputed_from_raw_text", **context)
            pt, nt = row.get("prompt_tokens"), row.get("generated_tokens")
            _require(_integer(pt, positive=True), "invalid_prompt_token_count", **context)
            _require(_integer(nt, positive=True) and nt <= plan["max_new_tokens"], "invalid_generated_token_count", **context)
            if "prompt_tokens" in expected:
                _equal(pt, expected["prompt_tokens"], "frozen_prompt_tokens_mismatch", **context)
            counts.append(pt)
            latency = row.get("latency_seconds")
            _require(_finite(latency, positive=True), "invalid_generation_latency", **context)
            seconds.append(float(latency))
            generated.append(nt)
            if "tokens_per_second" in row:
                _close(row["tokens_per_second"], nt / latency, "tokens_per_second_mismatch",
                       rel_tol=1e-6, abs_tol=1e-8, **context)
            hit = nt >= plan["max_new_tokens"]
            for field in ("limit_hit", "possible_truncation"):
                _require(type(row.get(field)) is bool and row[field] is hit,
                         "truncation_proxy_mismatch", field=field, **context)
            correct += int(is_correct)
            limits += int(hit)
        try:
            total_seconds = math.fsum(seconds)
        except OverflowError as exc:
            raise EvalIntegrityError("nonfinite_total_generation_seconds", method=method) from exc
        _require(_finite(total_seconds, positive=True), "nonfinite_total_generation_seconds", method=method)
        recomputed = {"correct": correct, "total": 32, "accuracy": correct / 32,
                      "limit_hit": limits, "possible_truncation": limits,
                      "output_tokens": sum(generated), "total_generated_tokens": sum(generated),
                      "total_prompt_tokens": sum(counts), "total_generation_seconds": total_seconds}
        for field in ("correct", "total", "limit_hit", "possible_truncation", "output_tokens"):
            _require(_integer(summary.get(field)) and summary[field] == recomputed[field],
                     "summary_raw_count_mismatch", method=method, field=field)
        for field in ("accuracy", "total_generation_seconds"):
            _close(summary.get(field), recomputed[field], "summary_raw_float_mismatch", method=method, field=field)
        for field in ("total_generated_tokens", "total_prompt_tokens"):
            if field in summary:
                _equal(summary[field], recomputed[field], "summary_raw_count_mismatch", method=method, field=field)
        for field, expected in (("prompt_rule", plan["prompt_rule"]), ("extraction_rule", EXTRACTION_RULE),
                                ("truncation_rule", TRUNCATION_RULE)):
            _equal(summary.get(field), expected, "summary_frozen_rule_mismatch", method=method, field=field)
        config = summary.get("config")
        _require(isinstance(config, dict), "summary_config_missing", method=method)
        for field, expected in (("samples", 32), ("sample_ids", ids), ("seed", 3407), ("threads", 4),
                                ("max_new_tokens", 256), ("device", "cpu"), ("dtype", "float32"),
                                ("dataset", "openai/gsm8k"), ("dataset_config", "main"), ("split", "test")):
            _equal(config.get(field), expected, "summary_frozen_config_mismatch", method=method, field=field)
        for field, expected in (("do_sample", False), ("num_beams", 1), ("enable_thinking", False)):
            if field in config:
                _equal(config[field], expected, "summary_frozen_config_mismatch", method=method, field=field)
        provenance = bundle.get("provenance")
        if "shared_protocol" in manifest:
            _require(isinstance(manifest["shared_protocol"], dict), "invalid_frozen_shared_protocol")
            _require(isinstance(provenance, dict), "provenance_missing", method=method)
            _equal(provenance.get("shared_protocol"), manifest["shared_protocol"],
                   "actual_protocol_differs_from_frozen_manifest", method=method)
        protocols[method] = _protocol(provenance, method, ids, counts, plan)
        constructions[method] = _construction(provenance, method)
        results[method] = recomputed
    reference = protocols["vanilla"]
    for method in METHODS[1:]:
        for field in SHARED_PROTOCOL_FIELDS:
            _equal(protocols[method][field], reference[field], "shared_protocol_mismatch", method=method, field=field)
    canonical = constructions["vanilla"]["canonical_tara_initial_adapter_sha256"]
    for method in METHODS[1:]:
        _equal(constructions[method]["canonical_tara_initial_adapter_sha256"], canonical,
               "canonical_initial_adapter_cross_method_mismatch", method=method)
    _equal(constructions["tara"]["residual_sha256"], constructions["balanced_tara"]["residual_sha256"],
           "tara_balanced_residual_fingerprint_mismatch")
    for field in ("trained_adapter_source", "trained_adapter_sha256"):
        _require(len({constructions[method][field] for method in METHODS}) == 3,
                 "trained_constructions_must_differ", field=field)
    return {"summary": results,
            "integrity": {"passed": True, "methods": list(METHODS), "rows_per_method": 32,
                          "ordered_sample_ids": ids, "manifest_content_sha256": manifest["content_sha256"],
                          "shared_protocol_fields_checked": list(SHARED_PROTOCOL_FIELDS),
                          "raw_predictions_reextracted": True, "raw_correctness_recomputed": True,
                          "raw_summaries_recomputed": True, "prompt_token_counts_equal": True,
                          "tara_balanced_residual_fingerprint_equal": True,
                          "trained_adapter_sources_distinct": True, "trained_adapter_hashes_distinct": True,
                          "recorded_training_global_step": 50,
                          "frozen_manifest_protocol_checked": "shared_protocol" in manifest,
                          "limitations": ["Pure data consistency receipt; does not read artifact bytes or execute models.",
                                          "Vanilla step-0 adapter may be unavailable; exactly 50 recorded training steps and distinct trained hash are checked."]}}
