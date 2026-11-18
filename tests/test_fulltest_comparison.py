"""Mock JSON/header-only full-test audits and lightweight paired statistics."""
import copy
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

FILE = Path(__file__).resolve().parents[1] / "compare_fulltest.py"
spec = importlib.util.spec_from_file_location("fulltest_comparison", FILE)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)
import efficient_llm.core.common as common  # noqa: E402
import gsm8k_full_benchmark as full
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402
from efficient_llm.training.evaluation_runner import summarize_rows  # noqa: E402


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def put_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fake_weights(path):
    header, offset = {}, 0
    for factor, shape in (("A", [16, 2]), ("B", [3, 16])):
        size = shape[0]*shape[1]*4
        header[f"base_model.model.model.layers.0.mlp.down_proj.lora_{factor}.weight"] = {
            "dtype": "F32", "shape": shape, "data_offsets": [offset, offset+size]}
        offset += size
    data = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"\0"*offset)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fulltest-comparison-")
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / "frozen_manifest.json"
        self.questions = [f"Synthetic frozen question {i}" for i in range(comparison.N)]
        frozen_rows = [{"sample_id": i, "question_sha256": comparison.hashlib.sha256(q.encode()).hexdigest(),
                        "gt": "1", "gt_sha256": comparison.hashlib.sha256(b"1").hexdigest(),
                        "prompt_sha256": comparison.hashlib.sha256(common.math_prompt(q).encode()).hexdigest(),
                        "prompt_tokens": 10} for i, q in enumerate(self.questions)]
        manifest = {"scope": "full", "expected_rows": comparison.N, "ordered_sample_ids": list(range(comparison.N)),
                    "dataset": {"name": "openai/gsm8k", "config": "main", "split": "test", "natural_order": True,
                                "num_rows": comparison.N, "fingerprint": "synthetic-frozen"},
                    "rows": frozen_rows, "content_sha256": comparison.hash_json(frozen_rows),
                    "model_identity": {"name_or_path": "synthetic-base", "config_sha256": "frozen-base"},
                    "tokenizer_identity": {"sha256": "synthetic-tokenizer"}, "chat_template_sha256": "synthetic-template",
                    "model_generation_config": {"do_sample": False},
                    "explicit_generation_kwargs": {"max_new_tokens": 256, "do_sample": False, "temperature": 0., "top_p": 1., "top_k": 0},
                    "threads": 4, "seed": 3407, "max_new_tokens": 256, "device": "cpu", "dtype": "float32", "enable_thinking": False,
                    "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE, "truncation_rule": TRUNCATION_RULE}
        manifest["protocol_sha256"] = full.protocol_sha256(manifest)
        put(self.manifest_path, manifest)
        self.frozen = comparison.verification_protocol(self.manifest_path)
        self.models = {label: self.model(label) for label in ("A", "E", "G")}
        self.raw = {}
        self.raw["A"] = self.completed("A", set(range(525)))
        self.raw["E"] = self.completed("E", set(range(515)) | set(range(600, 605)))
        self.raw["G"] = self.completed("G", set(range(530)))
        self.plan = {"root": str(comparison.PROJECT), "manifest": str(self.manifest_path),
                     "models": {key: str(value) for key, value in self.models.items()}, "baseline_expected_correct": 525,
                     "expected_parameters": {"A": 80, "E": 80, "G": 80}}
        put(self.root / "plan.json", self.plan)

    def tearDown(self):
        self.temp.cleanup()

    def model(self, label):
        path = self.root / "models" / label
        config = {"method": "vanilla", "rank": 16, "alpha": 16., "seed": 3407, "sampling_seed": 3407,
                  "model_name_or_path": "synthetic-base", "resolved_target_modules": ["model.layers.0.mlp.down_proj"],
                  "stage_id": "synthetic-stage-"+label, "epochs": 1., "train_samples": 512, "dev_samples": 256}
        config["config_hash"] = comparison.hash_json(config, compact=True)
        config["experiment_id"] = label
        sample = {"split": "train", "seed": 3407, "sampling_seed": 3407,
                  "train_sample_ids": list(range(512)), "dev_sample_ids": list(range(512, 768)),
                  "train_content_sha256": "frozen-train", "dev_content_sha256": "frozen-dev"}
        put(path / "config.json", config)
        put(path / "sampling.json", sample)
        put(path / "train_metrics.json", {"completed_steps": 128, "completed_epochs": 1, "trainable_parameters": 80})
        put(path / "status.json", {"status": "completed"})
        put(path / "integrity.json", {"passed": True})
        fake_weights(path / "adapter/adapter_model.safetensors")
        put(path / "adapter/adapter_config.json", {"r": 16, "lora_alpha": 16, "use_dora": False})
        provenance = {"base_identity": self.frozen["manifest"]["model_identity"],
                      "tokenizer_identity": self.frozen["manifest"]["tokenizer_identity"], "sampling": sample,
                      "config_hash": config["config_hash"], "adapter_sha256": comparison.digest(path / "adapter/adapter_model.safetensors"),
                      "adapter_config_sha256": comparison.digest(path / "adapter/adapter_config.json"),
                      "residual_sha256": None, "residual_metadata_sha256": None}
        put(path / "provenance.json", provenance)
        return path

    def completed(self, label, correct_indices):
        path = self.models[label]
        model = comparison.physical_identity(path, self.frozen, 80)
        folder = path / "full_verification"
        raw_path, summary_path = folder / "eval.jsonl", folder / "summary.json"
        context = {"phase": "verification", "explicit_verification": True, "manifest_path": str(self.manifest_path),
                   "provenance": model["provenance"], "experiment_identity": model["identity"], "dataset_fingerprint": "synthetic-frozen"}
        header = comparison._verification_header(context, self.frozen, raw_path, summary_path, 256)
        raw = []
        for i, q in enumerate(self.questions):
            prediction = "1" if i in correct_indices else "0"
            raw.append({"sample_id": i, "question": q, "gt": "1", "text": "#### "+prediction,
                        "pred": prediction, "correct": i in correct_indices, "prompt_tokens": 10, "generated_tokens": 3,
                        "latency_seconds": .1, "limit_hit": False, "possible_truncation": False,
                        "prompt_sha256": self.frozen["manifest"]["rows"][i]["prompt_sha256"],
                        "question_sha256": self.frozen["manifest"]["rows"][i]["question_sha256"],
                        "protocol_sha256": self.frozen["protocol_sha256"], "experiment_identity_sha256": header["experiment_identity_sha256"]})
        summary = {**summarize_rows(raw, max_new_tokens=256),
                   "config": {"phase": "verification", "dataset": "openai/gsm8k", "split": "test", "sample_ids": list(range(comparison.N)), "max_new_tokens": 256},
                   "context": context, "data_hash": self.frozen["manifest"]["content_sha256"], "raw_sha256": comparison.hash_json(raw),
                   "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE, "truncation_rule": TRUNCATION_RULE,
                   "verification": {"protocol_sha256": header["protocol_sha256"], "manifest_sha256": header["manifest_sha256"],
                                    "experiment_identity_sha256": header["experiment_identity_sha256"], "header_sha256": comparison.hash_json(header)}}
        summary["integrity"] = comparison.check_evaluation_rows(raw, summary)
        put_rows(raw_path, raw)
        put(summary_path, summary)
        put(folder / "verification_state.json", {"schema_version": 1, "status": "completed", "header": header,
                                                "header_sha256": comparison.hash_json(header), "completed_rows": comparison.N,
                                                "raw_sha256": summary["raw_sha256"], "summary_sha256": comparison.digest(summary_path)})
        return raw

    def make_pending(self, label, length, trailing=False):
        folder = self.models[label] / "full_verification"
        put_rows(folder / "eval.jsonl", self.raw[label][:length])
        if trailing:
            with (folder / "eval.jsonl").open("ab") as stream:
                stream.write(b'{"partial":')
        (folder / "summary.json").unlink()
        state = comparison.read(folder / "verification_state.json")
        state["status"] = "in_progress"
        put(folder / "verification_state.json", state)

    def test_complete_a_and_paired_bootstrap(self):
        result = comparison.compare(self.root, write=False)
        self.assertEqual([result["models"][k]["correct"] for k in ("A", "E", "G")], [525, 520, 530])
        pair = result["paired"]["E"]
        self.assertEqual([pair[k] for k in ("A_only", "candidate_only", "both", "neither")], [10, 5, 515, 789])
        self.assertEqual(pair["delta_correct_candidate_minus_A"], -5)
        self.assertAlmostEqual(pair["accuracy_difference"], -5/1319)
        self.assertEqual(pair["bootstrap_repetitions"], 50000)
        self.assertEqual(pair["bootstrap_seed"], 3407)
        self.assertTrue(pair["includes_zero"])
        self.assertIsNone(result["models"]["A"]["process_wall_seconds"])
        self.assertIn("不是无损", result["recommendations"]["E"])
        self.assertIn("E", result["resume_claims"])

    def test_identical_pairs_zero_ci_is_not_equivalence_claim(self):
        pair = comparison.paired_statistics(self.raw["A"], self.raw["A"])
        self.assertEqual(pair["bootstrap_95_ci"], [0., 0.])
        self.assertEqual(pair["both"], 525)
        self.assertIn("NOT equivalence", pair["interpretation"])

    def test_bootstrap_deterministic_and_in_correct_units(self):
        first = comparison.paired_statistics(self.raw["A"], self.raw["E"])
        second = comparison.paired_statistics(self.raw["A"], self.raw["E"])
        self.assertEqual(first, second)
        self.assertEqual(first["bootstrap_95_ci_pp"], [100*v for v in first["bootstrap_95_ci"]])
        self.assertLess(first["bootstrap_95_ci"][0], first["accuracy_difference"])
        self.assertGreater(first["bootstrap_95_ci"][1], first["accuracy_difference"])

    def test_partial_prefix_never_scores_or_creates_lock(self):
        self.make_pending("E", 17, trailing=True)
        folder = self.models["E"] / "full_verification"
        before = (folder / "eval.jsonl").read_bytes()
        result = comparison.compare(self.root, write=False)
        item = result["models"]["E"]
        self.assertEqual(item["status"], "pending")
        self.assertEqual(item["progress"]["validated_rows"], 17)
        self.assertNotIn("correct", item)
        self.assertNotIn("accuracy", item)
        self.assertNotIn("E", result["paired"])
        self.assertNotIn("E", result["resume_claims"])
        self.assertEqual((folder / "eval.jsonl").read_bytes(), before)
        self.assertFalse((folder / "verification_state.lock").exists())

    def test_all_rows_without_summary_are_still_pending(self):
        self.make_pending("E", comparison.N)
        result = comparison.compare(self.root, write=False)
        self.assertEqual(result["models"]["E"]["status"], "pending")
        self.assertEqual(result["models"]["E"]["progress"]["validated_rows"], 1319)
        self.assertNotIn("correct", result["models"]["E"])

    def test_writer_lock_disables_scoring_even_if_summary_exists(self):
        import fcntl
        lock = self.models["E"] / "full_verification/verification_state.lock"
        with lock.open("wb") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            result = comparison.compare(self.root, write=False)
            self.assertEqual(result["models"]["E"]["status"], "pending")
            self.assertNotIn("correct", result["models"]["E"])
            self.assertEqual(result["models"]["E"]["progress"]["observed_lines_unvalidated"], 1319)

    def test_raw_scoring_tamper_rejected_by_original_checker(self):
        folder = self.models["E"] / "full_verification"
        raw = copy.deepcopy(self.raw["E"])
        raw[0]["correct"] = False
        put_rows(folder / "eval.jsonl", raw)
        result = comparison.compare(self.root, write=False)
        self.assertEqual(result["models"]["E"]["status"], "invalid")
        self.assertNotIn("correct", result["models"]["E"])

    def test_state_summary_hash_tamper_is_rejected(self):
        folder = self.models["E"] / "full_verification"
        state = comparison.read(folder / "verification_state.json")
        state["summary_sha256"] = "bad"
        put(folder / "verification_state.json", state)
        result = comparison.compare(self.root, write=False)
        self.assertEqual(result["models"]["E"]["status"], "invalid")
        self.assertIn("receipt/hash", result["models"]["E"]["reason"])

    def test_wrong_question_hash_binding_is_rejected(self):
        raw = copy.deepcopy(self.raw["E"])
        raw[0]["question"] = "wrong question despite valid model"
        put_rows(self.models["E"] / "full_verification/eval.jsonl", raw)
        result = comparison.compare(self.root, write=False)
        self.assertEqual(result["models"]["E"]["status"], "invalid")
        self.assertNotIn("correct", result["models"]["E"])

    def test_physical_model_tamper_cannot_keep_score(self):
        path = self.models["E"] / "adapter/adapter_model.safetensors"
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        result = comparison.compare(self.root, write=False)
        self.assertEqual(result["models"]["E"]["status"], "invalid")
        self.assertIn("physical adapter hash", result["models"]["E"]["reason"])
        self.assertNotIn("E", result["resume_claims"])

    def test_atomic_output_and_stage_cost_not_generation_alias(self):
        put(self.root / "stages/E_full.json", {"status": "completed", "return_code": 0,
                                                "elapsed_seconds": 456., "peak_rss_bytes": 2048})
        result = comparison.compare(self.root)
        self.assertEqual(comparison.read(self.root / "results.json"), result)
        self.assertEqual(result["models"]["E"]["process_wall_seconds"], 456.)
        self.assertEqual(result["models"]["E"]["peak_rss_bytes"], 2048)
        self.assertNotEqual(result["models"]["E"]["process_wall_seconds"], result["models"]["E"]["total_generation_seconds"])
        text = (self.root / "FULLTEST_COMPARISON.md").read_text()
        self.assertIn("multiple", text)
        self.assertIn("No equivalence", text)
        self.assertFalse(list(self.root.glob(".*.tmp")))

    def test_documented_tokenizer_template_alias_is_exact_not_ignored(self):
        path = self.models["E"]
        provenance = comparison.read(path / "provenance.json")
        provenance["tokenizer_identity"]["chat_template_sha256"] = self.frozen["manifest"]["chat_template_sha256"]
        put(path / "provenance.json", provenance)
        model = comparison.physical_identity(path, self.frozen, 80)
        self.assertEqual(model["parameters"], 80)
        provenance["tokenizer_identity"]["chat_template_sha256"] = "wrong-template"
        put(path / "provenance.json", provenance)
        with self.assertRaisesRegex(ValueError, "tokenizer/template"):
            comparison.physical_identity(path, self.frozen, 80)

    def test_duplicate_or_reordered_ids_never_score(self):
        raw = copy.deepcopy(self.raw["E"])
        raw[1]["sample_id"] = 0
        put_rows(self.models["E"] / "full_verification/eval.jsonl", raw)
        result = comparison.compare(self.root, write=False)
        self.assertFalse(result["models"]["E"]["verified_full_test"])
        self.assertNotIn("correct", result["models"]["E"])
        self.assertNotIn("E", result["resume_claims"])

    def test_public_lock_creating_wrapper_and_model_loaders_are_never_called(self):
        import efficient_llm.training.evaluation_runner as experiment_evaluation  # noqa: E402
        with mock.patch.object(experiment_evaluation, "completed_verification_result", side_effect=AssertionError("public creates lock")), \
             mock.patch.object(full, "full_dataset", side_effect=AssertionError("dataset access")), \
             mock.patch.object(full, "load_method_model", side_effect=AssertionError("model load")), \
             mock.patch.object(full, "cached_base_identity", side_effect=AssertionError("base tensor rehash")):
            result = comparison.compare(self.root, write=False)
        self.assertTrue(result["models"]["A"]["verified_full_test"])


if __name__ == "__main__":
    unittest.main()
