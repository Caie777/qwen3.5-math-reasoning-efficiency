"""Synthetic 32-row JSON fixtures only; no model, artifacts, or generation."""
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
import unittest
from unittest import mock

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_prediction  # noqa: E402
from efficient_llm.training.peft.eval_integrity import EvalIntegrityError, METHODS, check_eval_bundles, manifest_rows_sha256  # noqa: E402

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def fixtures():
    rule = "Question: {question}\nPlease finish with #### <number>."
    frozen = [{"sample_id": 1000 + i, "question": f"问题 {i}: compute the answer.", "gt": str(i + 1),
               "prompt": rule.replace("{question}", f"问题 {i}: compute the answer."),
               "prompt_tokens": 20 + i, "chat_prompt_sha256": digest(f"chat-{i}"),
               "input_ids_sha256": digest(f"ids-{i}")} for i in range(32)]
    ids = [row["sample_id"] for row in frozen]
    plan = {"samples": 32, "sample_ids": ids, "seed": 3407, "threads": 4, "max_new_tokens": 256,
            "prompt_rule": rule, "extraction_rule": copy.deepcopy(EXTRACTION_RULE),
            "truncation_rule": TRUNCATION_RULE, "do_sample": False, "num_beams": 1,
            "device": "cpu", "dtype": "float32", "enable_thinking": False}
    shared = {"base_identity": {"repo": "synthetic/base", "cached_revision": "revision-1",
                                 "config_sha256": digest("config"), "weights_sha256": digest("weights")},
              "tokenizer_identity": {"class": "SyntheticTokenizer", "name": "synthetic/base",
                                      "vocab_size": 100, "pad_token_id": 0},
              "chat_template_sha256": digest("chat-template"),
              # Model defaults may sample: explicit kwargs deliberately override them.
              "model_generation_config": {"num_beams": 1, "num_return_sequences": 1,
                                           "pad_token_id": 0, "eos_token_id": 1,
                                           "do_sample": True, "temperature": .6, "top_k": 20},
              "explicit_generation_kwargs": {"max_new_tokens": 256, "do_sample": False,
                                             "temperature": 0., "top_p": 1., "top_k": 0, "pad_token_id": 0},
              "ordered_sample_ids": ids, "prompt_token_counts": [row["prompt_tokens"] for row in frozen],
              "seed": 3407, "threads": 4, "max_new_tokens": 256, "device": "cpu",
              "dtype": "float32", "enable_thinking": False}
    manifest = {"rows": frozen, "plan": plan, "content_sha256": manifest_rows_sha256(frozen),
                "shared_protocol": shared}
    bundles = {}
    for index, method in enumerate(METHODS):
        rows = []
        for i, expected in enumerate(frozen):
            text = ("I cannot answer." if i % (index + 3) == 0 else
                    f"An incorrect answer is #### {i + 100}." if i % 4 == 0 else
                    f"Reasoning 999. Final #### {expected['gt']}.000")
            pred = extract_prediction(text)
            tokens = 256 if (i + index) % 7 == 0 else 10 + i
            seconds = .25 + i * .02 + index * .1
            rows.append({"sample_id": expected["sample_id"], "question": expected["question"],
                         "gt": expected["gt"], "prompt": expected["prompt"], "text": text, "pred": pred,
                         "correct": pred is not None and pred == expected["gt"],
                         "prompt_tokens": expected["prompt_tokens"], "generated_tokens": tokens,
                         "latency_seconds": seconds, "tokens_per_second": tokens / seconds,
                         "limit_hit": tokens == 256, "possible_truncation": tokens == 256})
        correct = sum(row["correct"] for row in rows)
        limits = sum(row["limit_hit"] for row in rows)
        summary = {"config": {"samples": 32, "sample_ids": ids, "seed": 3407, "threads": 4,
                              "max_new_tokens": 256, "device": "cpu", "dtype": "float32",
                              "dataset": "openai/gsm8k", "dataset_config": "main", "split": "test",
                              "adapter_path": f"/synthetic/{method}/adapter"},
                   "prompt_rule": rule, "extraction_rule": copy.deepcopy(EXTRACTION_RULE),
                   "truncation_rule": TRUNCATION_RULE,
                   "correct": correct, "total": 32, "accuracy": correct / 32,
                   "output_tokens": sum(row["generated_tokens"] for row in rows),
                   "total_generation_seconds": sum(row["latency_seconds"] for row in rows),
                   "limit_hit": limits, "possible_truncation": limits}
        construction = {"method": method, "trained_adapter_source": f"/synthetic/{method}/adapter_model.safetensors",
                        "trained_adapter_sha256": digest("trained-" + method), "training_global_step": 50,
                        "initial_adapter_sha256": None if method == "vanilla" else digest("canonical-init"),
                        "canonical_tara_initial_adapter_sha256": digest("canonical-init"),
                        "residual_source": None if method == "vanilla" else "/synthetic/init_checkpoint/residual.safetensors",
                        "residual_sha256": None if method == "vanilla" else digest("residual"),
                        "load_order": ["load original base", "attach trained vanilla adapter", "eval"] if method == "vanilla" else
                                      ["load original base", "restore canonical TaRA residual", "attach trained adapter", "eval"]}
        bundles[method] = {"rows": rows, "summary": summary,
                           "provenance": {"shared_protocol": copy.deepcopy(shared), "construction": construction,
                                          "method_specific_wall_seconds": index + .5}}
    return manifest, bundles

class TestEvalIntegrity(unittest.TestCase):
    def setUp(self):
        self.manifest, self.bundles = fixtures()

    def check(self):
        return check_eval_bundles(self.manifest, self.bundles)

    def test_three_distinct_constructions_pass_and_raw_summaries_recomputed_without_io(self):
        before = copy.deepcopy((self.manifest, self.bundles))
        with mock.patch("builtins.open", side_effect=AssertionError("Pure checker must not open files")):
            result = self.check()
        self.assertTrue(result["integrity"]["passed"])
        self.assertEqual(set(result["summary"]), set(METHODS))
        for method in METHODS:
            rows = self.bundles[method]["rows"]
            computed = result["summary"][method]
            self.assertEqual(computed["correct"], sum(row["correct"] for row in rows))
            self.assertEqual(computed["total_generated_tokens"], sum(row["generated_tokens"] for row in rows))
            self.assertEqual(computed["total_prompt_tokens"], sum(row["prompt_tokens"] for row in rows))
            self.assertAlmostEqual(computed["total_generation_seconds"], math.fsum(row["latency_seconds"] for row in rows))
        self.assertEqual((self.manifest, self.bundles), before)
        json.dumps(result, allow_nan=False)

    def test_manifest_hash_includes_all_frozen_row_fields_and_default_json_separators(self):
        expected = hashlib.sha256(json.dumps(self.manifest["rows"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(manifest_rows_sha256(self.manifest["rows"]), expected)
        self.manifest["rows"][0]["input_ids_sha256"] = digest("changed")
        with self.assertRaisesRegex(EvalIntegrityError, "manifest_content_hash_mismatch"):
            self.check()

    def test_exact_methods_32_unique_ordered_ids(self):
        corruptions = [lambda m, b: b.pop("tara"),
                       lambda m, b: b.update(other=copy.deepcopy(b["vanilla"])),
                       lambda m, b: b["tara"]["rows"].pop(),
                       lambda m, b: b["tara"]["rows"].reverse(),
                       lambda m, b: b["tara"]["rows"][1].update(sample_id=b["tara"]["rows"][0]["sample_id"])]
        for corrupt in corruptions:
            manifest, bundles = fixtures()
            corrupt(manifest, bundles)
            with self.subTest(corrupt=corrupt), self.assertRaises(EvalIntegrityError):
                check_eval_bundles(manifest, bundles)

    def test_question_gt_prompt_and_prompt_tokens_match_frozen(self):
        for field, invalid in (("question", "different"), ("gt", "999"), ("prompt", "different"), ("prompt_tokens", 999)):
            self.manifest, self.bundles = fixtures()
            self.bundles["tara"]["rows"][1][field] = invalid
            with self.subTest(field=field), self.assertRaises(EvalIntegrityError) as caught:
                self.check()
            self.assertEqual(caught.exception.method, "tara")
            self.assertEqual(caught.exception.sample_id, 1001)

    def test_prompt_counts_still_compared_between_methods_without_manifest_counts(self):
        self.manifest.pop("shared_protocol")
        for row in self.manifest["rows"]:
            row.pop("prompt_tokens")
        self.manifest["content_sha256"] = manifest_rows_sha256(self.manifest["rows"])
        self.bundles["tara"]["rows"][1]["prompt_tokens"] += 1
        self.bundles["tara"]["provenance"]["shared_protocol"]["prompt_token_counts"][1] += 1
        with self.assertRaisesRegex(EvalIntegrityError, "shared_protocol_mismatch"):
            self.check()

    def test_predictions_and_correctness_reextracted_none_is_always_wrong(self):
        row = self.bundles["vanilla"]["rows"][0]
        self.assertIsNone(row["pred"])
        row["correct"] = True
        with self.assertRaisesRegex(EvalIntegrityError, "correctness_not_recomputed"):
            self.check()
        self.manifest, self.bundles = fixtures()
        self.bundles["tara"]["rows"][1]["pred"] = "999"
        with self.assertRaisesRegex(EvalIntegrityError, "prediction_not_reextracted"):
            self.check()
        self.manifest, self.bundles = fixtures()
        del self.bundles["vanilla"]["rows"][0]["pred"]
        with self.assertRaisesRegex(EvalIntegrityError, "raw_prediction_field_missing"):
            self.check()

    def test_positive_integer_tokens_finite_latencies_and_cap_enforced(self):
        invalids = [("prompt_tokens", 0), ("prompt_tokens", True), ("generated_tokens", 0),
                    ("generated_tokens", 257), ("generated_tokens", 1.5), ("generated_tokens", True),
                    ("latency_seconds", 0), ("latency_seconds", float("nan")),
                    ("latency_seconds", float("inf")), ("tokens_per_second", -1)]
        for field, invalid in invalids:
            self.manifest, self.bundles = fixtures()
            self.bundles["tara"]["rows"][0][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(EvalIntegrityError):
                self.check()

    def test_limit_and_possible_truncation_equal_documented_proxy(self):
        for field in ("limit_hit", "possible_truncation"):
            self.manifest, self.bundles = fixtures()
            row = self.bundles["vanilla"]["rows"][0]
            self.assertEqual(row["generated_tokens"], 256)
            row[field] = False
            with self.subTest(field=field), self.assertRaisesRegex(EvalIntegrityError, "truncation_proxy_mismatch"):
                self.check()

    def test_all_summary_raw_totals_and_rule_fields_checked(self):
        fields = ("correct", "total", "accuracy", "limit_hit", "possible_truncation", "output_tokens",
                  "total_generation_seconds", "total_generated_tokens", "total_prompt_tokens")
        for field in fields:
            self.manifest, self.bundles = fixtures()
            summary = self.bundles["balanced_tara"]["summary"]
            summary[field] = summary.get(field, 0) + 1
            with self.subTest(field=field), self.assertRaises(EvalIntegrityError):
                self.check()
        for field in ("prompt_rule", "extraction_rule", "truncation_rule"):
            self.manifest, self.bundles = fixtures()
            self.bundles["tara"]["summary"][field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(EvalIntegrityError, "summary_frozen_rule_mismatch"):
                self.check()

    def test_config_fields_must_match_frozen_plan(self):
        for field, value in (("samples", 31), ("seed", 42), ("threads", 8), ("max_new_tokens", 255),
                             ("sample_ids", list(reversed(self.manifest["plan"]["sample_ids"]))),
                             ("device", "cuda"), ("dtype", "float16"), ("do_sample", True),
                             ("dataset", "other"), ("dataset_config", "other"), ("split", "train"),
                             ("enable_thinking", True)):
            self.manifest, self.bundles = fixtures()
            self.bundles["tara"]["summary"]["config"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(EvalIntegrityError, "summary_frozen_config_mismatch"):
                self.check()

    def test_frozen_manifest_protocol_blocks_simultaneous_three_way_drift(self):
        for method in METHODS:
            self.bundles[method]["provenance"]["shared_protocol"]["tokenizer_identity"]["vocab_size"] += 1
        with self.assertRaisesRegex(EvalIntegrityError, "actual_protocol_differs_from_frozen_manifest"):
            self.check()

    def test_shared_generation_and_tokenizer_fields_checked_without_comparing_construction(self):
        self.manifest.pop("shared_protocol")
        self.bundles["balanced_tara"]["provenance"]["shared_protocol"]["chat_template_sha256"] = digest("other-template")
        with self.assertRaisesRegex(EvalIntegrityError, "shared_protocol_mismatch"):
            self.check()
        self.manifest, self.bundles = fixtures()
        self.bundles["tara"]["provenance"]["audit_notes"] = {"different": "expected"}
        self.assertTrue(self.check()["integrity"]["passed"])

    def test_greedy_protocol_temperature_key_pad_and_default_beams_enforced(self):
        mutations = [lambda p: p["explicit_generation_kwargs"].update(do_sample=True),
                     lambda p: p["explicit_generation_kwargs"].update(temperature=.1),
                     lambda p: p["explicit_generation_kwargs"].pop("temperature"),
                     lambda p: p["explicit_generation_kwargs"].update(temp=0, temperature=None),
                     lambda p: p["explicit_generation_kwargs"].update(top_p=.9),
                     lambda p: p["explicit_generation_kwargs"].update(top_k=5),
                     lambda p: p["explicit_generation_kwargs"].update(pad_token_id=99),
                     lambda p: p["model_generation_config"].update(num_beams=2),
                     lambda p: p["model_generation_config"].update(num_return_sequences=2),
                     lambda p: p["model_generation_config"].update(penalty_alpha=.1)]
        for mutate in mutations:
            self.manifest, self.bundles = fixtures()
            self.manifest.pop("shared_protocol")
            mutate(self.bundles["tara"]["provenance"]["shared_protocol"])
            with self.subTest(mutate=mutate), self.assertRaises(EvalIntegrityError):
                self.check()

    def test_initial_adapter_and_nontrained_constructions_rejected(self):
        mutations = [lambda c: c.update(training_global_step=0),
                     lambda c: c.update(training_global_step=49),
                     lambda c: c.update(training_global_step=51),
                     lambda c: c.update(trained_adapter_source="/synthetic/init_checkpoint/adapter_model.safetensors"),
                     lambda c: c.update(trained_adapter_sha256=c["canonical_tara_initial_adapter_sha256"]),
                     lambda c: c.update(initial_adapter_sha256=digest("wrong-init")),
                     lambda c: c.update(method="not-tara")]
        for mutate in mutations:
            self.manifest, self.bundles = fixtures()
            mutate(self.bundles["tara"]["provenance"]["construction"])
            with self.subTest(mutate=mutate), self.assertRaises(EvalIntegrityError):
                self.check()
        self.manifest, self.bundles = fixtures()
        self.assertIsNone(self.bundles["vanilla"]["provenance"]["construction"]["initial_adapter_sha256"])
        self.assertTrue(self.check()["integrity"]["passed"])

    def test_tara_balanced_residual_fingerprints_equal_vanilla_has_no_residual(self):
        self.bundles["balanced_tara"]["provenance"]["construction"]["residual_sha256"] = digest("wrong-residual")
        with self.assertRaisesRegex(EvalIntegrityError, "tara_balanced_residual_fingerprint_mismatch"):
            self.check()
        self.manifest, self.bundles = fixtures()
        self.bundles["vanilla"]["provenance"]["construction"]["residual_source"] = "/residual"
        with self.assertRaisesRegex(EvalIntegrityError, "vanilla_must_not_use_tara_residual"):
            self.check()

    def test_residual_must_be_recorded_before_attaching_trained_tara_adapter(self):
        construction = self.bundles["tara"]["provenance"]["construction"]
        construction["load_order"][1], construction["load_order"][2] = (
            construction["load_order"][2], construction["load_order"][1])
        with self.assertRaisesRegex(EvalIntegrityError, "incorrect_recorded_model_construction_order"):
            self.check()

    def test_canonical_init_and_trained_artifact_identity_checks(self):
        self.bundles["vanilla"]["provenance"]["construction"]["canonical_tara_initial_adapter_sha256"] = digest("other-init")
        with self.assertRaisesRegex(EvalIntegrityError, "canonical_initial_adapter_cross_method_mismatch"):
            self.check()
        self.manifest, self.bundles = fixtures()
        self.bundles["balanced_tara"]["provenance"]["construction"]["trained_adapter_sha256"] = (
            self.bundles["tara"]["provenance"]["construction"]["trained_adapter_sha256"])
        with self.assertRaisesRegex(EvalIntegrityError, "trained_constructions_must_differ"):
            self.check()

    def test_aggregate_latency_overflow_rejected_with_integrity_error(self):
        for row in self.bundles["vanilla"]["rows"]:
            row["latency_seconds"] = 1e308
            row["tokens_per_second"] = row["generated_tokens"] / row["latency_seconds"]
        with self.assertRaisesRegex(EvalIntegrityError, "nonfinite_total_generation_seconds"):
            self.check()

    def test_small_float_summation_roundoff_accepted_but_nonfinite_summary_rejected(self):
        self.bundles["tara"]["summary"]["total_generation_seconds"] += 1e-10
        self.assertTrue(self.check()["integrity"]["passed"])
        self.bundles["tara"]["summary"]["accuracy"] = float("nan")
        with self.assertRaisesRegex(EvalIntegrityError, "summary_raw_float_mismatch"):
            self.check()

if __name__ == "__main__":
    unittest.main()
