"""Mock generation and synthetic manifests only; no Qwen/dataset/train/cal I/O."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.core.common as common  # noqa: E402
import efficient_llm.training.evaluation_runner as evaluation  # noqa: E402
import gsm8k_full_benchmark as full
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402

def samples(count=3):
    return [{"sample_id": i + 10, "question": f"question {i}", "answer": f"reason #### {i + 1}"}
            for i in range(count)]

def context():
    return {"phase": "screening", "dataset_split": "train", "train_ids": [0, 1, 2],
            "dev_ids": [10, 11, 12], "data_hash": "synthetic-dev-hash",
            "provenance": {"adapter_sha256": "adapter", "residual_sha256": "residual"}}

def experiment_identity():
    return {"config_hash": "config-a", "experiment_dir": "/synthetic/experiment-a",
            "base_identity": {"base": "mock"}, "tokenizer_identity": {"tokenizer": "mock"},
            "adapter_sha256": "trained-adapter", "adapter_config_sha256": "adapter-config",
            "residual_sha256": None, "residual_metadata_sha256": None}

def generated(text="#### 1", tokens=2, seconds=.5):
    return {"text": text, "prompt_tokens": 5, "generated_tokens": tokens,
            "latency_seconds": seconds, "tokens_per_second": tokens / seconds}

class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return "CHAT " + messages[0]["content"]

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False}
        return {"input_ids": [1, 2, 3, 4, 5]}

def frozen_fixture():
    dataset = samples()
    tokenizer = FakeTokenizer()
    rows = []
    for i, source in enumerate(dataset):
        source["sample_id"] = i
        prompt = common.math_prompt(source["question"])
        gt = str(i + 1)
        chat = common.chat_text(tokenizer, [{"role": "user", "content": prompt}], True)
        rows.append({"sample_id": i, "gt": gt, "question_sha256": evaluation._hash_text(source["question"]),
                     "gt_sha256": evaluation._hash_text(gt), "prompt_sha256": evaluation._hash_text(prompt),
                     "chat_prompt_sha256": evaluation._hash_text(chat), "input_ids_sha256": evaluation._hash_json([1, 2, 3, 4, 5]),
                     "prompt_tokens": 5})
    manifest = {"scope": "full", "expected_rows": 3, "dataset": {"name": "openai/gsm8k", "config": "main",
                "split": "test", "natural_order": True, "num_rows": 3, "fingerprint": "frozen-data"},
                "ordered_sample_ids": [0, 1, 2], "rows": rows, "content_sha256": evaluation._hash_json(rows),
                "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                "truncation_rule": TRUNCATION_RULE, "model_identity": {"base": "mock"},
                "tokenizer_identity": {"tokenizer": "mock"}, "chat_template_sha256": "template",
                "model_generation_config": {"eos_token_id": 1}, "explicit_generation_kwargs": {
                    "max_new_tokens": 256, "do_sample": False, "temperature": 0., "top_p": 1., "top_k": 0, "pad_token_id": 0},
                "threads": 4, "seed": 3407, "max_new_tokens": 256, "device": "cpu", "dtype": "float32", "enable_thinking": False}
    manifest["protocol_sha256"] = full.protocol_sha256(manifest)
    return dataset, tokenizer, manifest

class TestExperimentEvaluation(unittest.TestCase):
    def setUp(self):
        temporary_root = common.ROOT / "outputs/peft_experiments/_patch_v3"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw, self.summary = self.root / "dev.jsonl", self.root / "dev_summary.json"

    def run_eval(self, **changes):
        args = dict(model=object(), tokenizer=object(), dataset=samples(), output_jsonl=self.raw,
                    summary_path=self.summary, split="train", max_new_tokens=4, context=context())
        args.update(changes)
        return evaluation.evaluate_samples(**args)

    @mock.patch.object(common, "generate")
    def test_arbitrary_count_raw_summary_and_protocol_reuse(self, generate):
        generate.side_effect = [generated("#### 1", 2, .5), generated("no numeric answer", 4, 1), generated("#### 99", 3, 2)]
        summary = self.run_eval()
        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["accuracy"], 1 / 3)
        self.assertEqual(summary["mean_generated_tokens"], 3)
        self.assertEqual(summary["median_generated_tokens"], 3)
        self.assertEqual(summary["total_generation_seconds"], 3.5)
        self.assertEqual(summary["limit_hit"], 1)
        self.assertEqual(summary["context"], context())
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        self.assertIsNone(rows[1]["pred"])
        self.assertFalse(rows[1]["correct"])
        self.assertTrue(evaluation.check_evaluation_rows(rows, summary)["passed"])
        self.assertEqual(json.loads(self.summary.read_text()), summary)
        self.assertEqual(generate.call_args_list[0].args[2], common.math_prompt("question 0"))
        self.assertEqual(generate.call_args_list[0].kwargs, {"max_new_tokens": 4})

    @mock.patch.object(common, "generate")
    def test_single_sample_no_hardcoded_count(self, generate):
        generate.return_value = generated()
        ctx = context()
        ctx["dev_ids"] = [10]
        result = self.run_eval(dataset=samples(1), context=ctx)
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["accuracy"], 1)

    @mock.patch.object(common, "generate")
    def test_screening_rejects_test_without_iterating(self, generate):
        class ExplosiveDataset:
            def __iter__(self):
                raise AssertionError("test rows accessed")
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            self.run_eval(split="test", dataset=ExplosiveDataset())
        generate.assert_not_called()
        self.assertFalse(self.raw.exists())

    @mock.patch.object(common, "generate")
    def test_invalid_selection_fails_before_output_or_generation(self, generate):
        for key, value in [("train_ids", [10]), ("dev_ids", [12, 11, 10]), ("dev_ids", [10, 10, 12]),
                           ("train_ids", None), ("dataset_split", "test"), ("data_hash", None)]:
            ctx = context()
            ctx[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.run_eval(context=ctx)
        generate.assert_not_called()
        self.assertFalse(self.raw.exists())

    @mock.patch.object(common, "generate")
    def test_screening_resume_is_refused_before_generation_or_output(self, generate):
        with self.assertRaisesRegex(ValueError, "never screening"):
            self.run_eval(resume=True)
        generate.assert_not_called()
        self.assertFalse(self.raw.exists())

    @mock.patch.object(common, "generate")
    def test_existing_either_file_refused(self, generate):
        for existing in (self.raw, self.summary):
            existing.write_text("untouched")
            with self.assertRaises(FileExistsError):
                self.run_eval()
            self.assertEqual(existing.read_text(), "untouched")
            existing.unlink()
        generate.assert_not_called()

    @mock.patch.object(common, "generate")
    def test_invalid_generated_values_leave_no_complete_summary(self, generate):
        for field, value in [("generated_tokens", 0), ("generated_tokens", 5), ("generated_tokens", True),
                             ("prompt_tokens", 0), ("latency_seconds", float("nan")), ("tokens_per_second", 0)]:
            item = generated()
            item[field] = value
            generate.return_value = item
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.run_eval()
            self.assertFalse(self.summary.exists())
            self.raw.unlink(missing_ok=True)

    @mock.patch.object(common, "generate")
    def test_generation_failure_preserves_raw_prefix_but_no_summary(self, generate):
        generate.side_effect = [generated(), RuntimeError("mock generation failure")]
        with self.assertRaises(RuntimeError):
            self.run_eval()
        self.assertEqual(len(self.raw.read_text().splitlines()), 1)
        self.assertFalse(self.summary.exists())

    @mock.patch.object(common, "generate", return_value=generated())
    def test_raw_and_summary_tampering_fail(self, generate):
        summary = self.run_eval()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        for key, value in [("accuracy", 1), ("output_tokens", 99), ("truncation_rule", "new"), ("raw_sha256", "changed")]:
            changed = copy.deepcopy(summary)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.check_evaluation_rows(rows, changed)
        for key, value in [("correct", False), ("pred", None), ("limit_hit", True), ("possible_truncation", True)]:
            changed = copy.deepcopy(rows)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.check_evaluation_rows(changed, summary)

    def test_verification_requires_explicit_separate_phase(self):
        for ctx in ({"phase": "verification"}, {"phase": "verification", "explicit_verification": True}, {"phase": "other"}):
            with self.assertRaises(ValueError):
                self.run_eval(context=ctx, split="test")

    @mock.patch.object(full, "EXPECTED_ROWS", 3)
    @mock.patch.object(full, "verify_loaded_protocol", return_value={})
    @mock.patch.object(full, "full_dataset", side_effect=AssertionError("no dataset loads"))
    @mock.patch.object(common, "load_model", side_effect=AssertionError("no model loads"))
    @mock.patch.object(common, "generate")
    def test_explicit_full_bridge_reuses_verifier_and_unified_loop(self, generate, load_model, full_dataset, verifier):
        dataset, tokenizer, manifest = frozen_fixture()
        manifest_path = self.root / "frozen.json"
        manifest_path.write_text(json.dumps(manifest))
        info = evaluation.verification_protocol(manifest_path)
        self.assertEqual(info["manifest"], manifest)
        generate.side_effect = [generated("#### 1"), generated("#### 2"), generated("#### 3")]
        result = self.run_eval(dataset=dataset, tokenizer=tokenizer, split="test", max_new_tokens=256,
                               context={"phase": "verification", "explicit_verification": True,
                                        "manifest_path": str(manifest_path), "dataset_fingerprint": "frozen-data",
                                        "experiment_identity": experiment_identity()})
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["verification"]["protocol_sha256"], manifest["protocol_sha256"])
        verifier.assert_called_once()
        full_dataset.assert_not_called()
        load_model.assert_not_called()

    @mock.patch.object(full, "EXPECTED_ROWS", 3)
    @mock.patch.object(full, "verify_loaded_protocol", return_value={})
    @mock.patch.object(common, "generate")
    def test_verification_refuses_data_prompt_and_length_drift(self, generate, verifier):
        for change in ("question", "chat", "length", "fingerprint", "order"):
            dataset, tokenizer, manifest = frozen_fixture()
            path = self.root / "frozen.json"
            ctx = {"phase": "verification", "explicit_verification": True,
                   "manifest_path": str(path), "dataset_fingerprint": "frozen-data",
                   "experiment_identity": experiment_identity()}
            limit = 256
            if change == "question":
                dataset[0]["question"] += "changed"
            elif change == "chat":
                manifest["rows"][0]["chat_prompt_sha256"] = "changed"
                manifest["content_sha256"] = evaluation._hash_json(manifest["rows"])
            elif change == "length":
                limit = 255
            elif change == "fingerprint":
                ctx["dataset_fingerprint"] = "changed"
            else:
                dataset.reverse()
            path.write_text(json.dumps(manifest))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_eval(dataset=dataset, tokenizer=tokenizer, split="test", max_new_tokens=limit, context=ctx)
            self.assertFalse(self.raw.exists())
        generate.assert_not_called()

    @mock.patch.object(full, "EXPECTED_ROWS", 3)
    def test_verification_manifest_hash_and_scope_drift(self):
        for key, value in [("scope", "smoke"), ("content_sha256", "wrong"), ("protocol_sha256", "wrong"),
                           ("ordered_sample_ids", [0, 2, 1]), ("expected_rows", 2)]:
            _, _, manifest = frozen_fixture()
            manifest[key] = value
            path = self.root / "frozen.json"
            path.write_text(json.dumps(manifest))
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.verification_protocol(path)

@mock.patch.object(full, "EXPECTED_ROWS", 3)
@mock.patch.object(full, "verify_loaded_protocol", return_value={})
class TestVerificationResume(unittest.TestCase):
    def setUp(self):
        temporary_root = common.ROOT / "outputs/peft_experiments/_patch_v3"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.dataset, self.tokenizer, self.manifest = frozen_fixture()
        self.manifest_path = self.root / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.raw, self.summary = self.root / "eval.jsonl", self.root / "summary.json"
        self.state = self.root / "verification_state.json"
        self.context = {"phase": "verification", "explicit_verification": True,
                        "manifest_path": str(self.manifest_path), "dataset_fingerprint": "frozen-data",
                        "experiment_identity": experiment_identity()}

    def evaluate(self, **changes):
        args = {"model": object(), "tokenizer": self.tokenizer, "dataset": self.dataset,
                "output_jsonl": self.raw, "summary_path": self.summary, "split": "test",
                "max_new_tokens": 256, "context": self.context}
        args.update(changes)
        return evaluation.evaluate_samples(**args)

    def interrupt(self, count=1):
        with mock.patch.object(common, "generate", side_effect=[generated(f"#### {i + 1}") for i in range(count)] + [RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.evaluate()
        self.assertFalse(self.summary.exists())
        self.assertEqual(json.loads(self.state.read_text())["status"], "in_progress")

    def test_fresh_absent_or_empty_raw_starts_with_either_resume_flag(self, verifier):
        for resume in (False, True):
            for empty_raw in (False, True):
                root = self.root / f"case-{resume}-{empty_raw}"
                root.mkdir()
                # A lock-only directory is fresh too; a persistent lock inode is
                # not evidence of partial/completed work.
                (root / "verification_state.lock").touch()
                raw, summary = root / "eval.jsonl", root / "summary.json"
                if empty_raw:
                    raw.touch()
                with self.subTest(resume=resume, empty_raw=empty_raw), mock.patch.object(common, "generate", return_value=generated()) as generate:
                    result = self.evaluate(resume=resume, output_jsonl=raw, summary_path=summary)
                self.assertEqual(generate.call_count, 3)
                self.assertEqual(result["verification"]["resumed_from_row"], 0)

    def test_resume_skips_valid_prefix_binds_header_and_completes(self, verifier):
        self.interrupt()
        first_bytes = self.raw.read_bytes()
        state = json.loads(self.state.read_text())
        self.assertEqual(state["header"]["experiment_identity"], experiment_identity())
        with mock.patch.object(common, "generate", side_effect=[generated("#### 2"), generated("#### 3")]) as generate:
            result = self.evaluate(resume=True)
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(self.raw.read_bytes().startswith(first_bytes))
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["total_generation_seconds"], 1.5)
        self.assertEqual(result["verification"]["resumed_from_row"], 1)
        self.assertEqual(result["verification"]["rows_generated_this_invocation"], 2)
        complete = json.loads(self.state.read_text())
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(complete["raw_sha256"], result["raw_sha256"])
        self.assertEqual(complete["header"], state["header"])
        self.assertTrue((self.root / "verification_state.lock").exists())

    def test_partial_tail_truncated_only_after_prefix_validation(self, verifier):
        self.interrupt()
        first_bytes = self.raw.read_bytes()
        with self.raw.open("ab") as stream:
            stream.write(b'{"sample_id": 1, "text": "partial')
        with mock.patch.object(common, "generate", side_effect=[generated("#### 2"), generated("#### 3")]):
            self.evaluate(resume=True)
        self.assertTrue(self.raw.read_bytes().startswith(first_bytes))
        self.assertNotIn(b"partial", self.raw.read_bytes())
        self.assertEqual(len(self.raw.read_text().splitlines()), 3)

    def test_bad_complete_prefix_never_deleted_even_with_partial_tail(self, verifier):
        self.interrupt()
        original = json.loads(self.raw.read_text())
        mutations = {"sample_id": 1, "question": "wrong", "question_sha256": "wrong", "gt": "99",
                     "pred": "wrong", "correct": False, "prompt_tokens": 6, "prompt_sha256": "wrong",
                     "generated_tokens": 0, "latency_seconds": float("nan"), "limit_hit": True,
                     "possible_truncation": True, "protocol_sha256": "wrong", "experiment_identity_sha256": "wrong"}
        for key, value in mutations.items():
            changed = dict(original)
            changed[key] = value
            raw = (json.dumps(changed) + "\n").encode() + b'{"partial"'
            self.raw.write_bytes(raw)
            state_bytes = self.state.read_bytes()
            with self.subTest(key=key), mock.patch.object(common, "generate") as generate, self.assertRaises(ValueError):
                self.evaluate(resume=True)
            generate.assert_not_called()
            self.assertEqual(self.raw.read_bytes(), raw)
            self.assertEqual(self.state.read_bytes(), state_bytes)
            self.assertFalse(self.summary.exists())

    def test_complete_bad_json_blank_or_extra_rows_refused_untouched(self, verifier):
        self.interrupt()
        original = self.raw.read_bytes()
        for suffix in (b"not-json\n", b"\n", original, original * 3):
            raw = original + suffix + b"partial"
            self.raw.write_bytes(raw)
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                self.evaluate(resume=True)
            self.assertEqual(self.raw.read_bytes(), raw)

    def test_identity_drift_refuses_before_tail_repair(self, verifier):
        self.interrupt()
        raw = self.raw.read_bytes() + b"partial"
        self.raw.write_bytes(raw)
        for key, value in {"config_hash": "new", "experiment_dir": "/new", "base_identity": {"base": "new"},
                           "tokenizer_identity": {"tok": "new"}, "adapter_sha256": "new", "adapter_config_sha256": "new",
                           "residual_sha256": "new", "residual_metadata_sha256": "new"}.items():
            ctx = copy.deepcopy(self.context)
            ctx["experiment_identity"][key] = value
            with self.subTest(key=key), mock.patch.object(common, "generate") as generate, self.assertRaises(ValueError):
                self.evaluate(resume=True, context=ctx)
            generate.assert_not_called()
            self.assertEqual(self.raw.read_bytes(), raw)
        # A manifest with identical JSON values but different physical bytes also drifts.
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))
        with self.assertRaisesRegex(ValueError, "header"):
            self.evaluate(resume=True)
        self.assertEqual(self.raw.read_bytes(), raw)

    def test_stable_identity_still_required_without_state(self, verifier):
        for key in experiment_identity():
            ctx = copy.deepcopy(self.context)
            del ctx["experiment_identity"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate(context=ctx)
        self.assertFalse(self.raw.exists())

    def test_missing_state_can_be_inferred_only_from_valid_bound_prefix(self, verifier):
        self.interrupt()
        self.state.unlink()
        first_bytes = self.raw.read_bytes()
        with self.raw.open("ab") as stream:
            stream.write(b"partial tail")
        with mock.patch.object(common, "generate", side_effect=[generated("#### 2"), generated("#### 3")]) as generate:
            result = self.evaluate()
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(self.raw.read_bytes().startswith(first_bytes))
        self.assertEqual(result["verification"]["resumed_from_row"], 1)
        self.assertEqual(json.loads(self.state.read_text())["status"], "completed")

    def test_missing_header_rejects_unbound_or_unverifiable_rows(self, verifier):
        self.interrupt()
        self.state.unlink()
        row = json.loads(self.raw.read_text())
        for key in ("protocol_sha256", "experiment_identity_sha256", "question_sha256"):
            changed = dict(row)
            changed.pop(key)
            original = (json.dumps(changed) + "\npartial").encode()
            self.raw.write_bytes(original)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate()
            self.assertEqual(self.raw.read_bytes(), original)
            self.assertFalse(self.state.exists())
        self.raw.write_bytes(b"partial-only")
        with self.assertRaisesRegex(ValueError, "cannot infer"):
            self.evaluate(resume=True)
        self.assertEqual(self.raw.read_bytes(), b"partial-only")
        self.assertFalse(self.state.exists())

    def test_existing_raw_without_state_refused_even_fresh(self, verifier):
        self.raw.write_text("untouched\n")
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertEqual(self.raw.read_text(), "untouched\n")
        self.assertFalse(self.state.exists())

    def test_existing_incomplete_state_automatically_resumes_without_flag(self, verifier):
        self.interrupt()
        before = self.raw.read_bytes()
        with mock.patch.object(common, "generate", side_effect=[generated("#### 2"), generated("#### 3")]) as generate:
            result = self.evaluate()
        self.assertEqual(generate.call_count, 2)
        self.assertTrue(self.raw.read_bytes().startswith(before))
        self.assertEqual(result["verification"]["resumed_from_row"], 1)

    def test_all_raw_complete_summary_missing_finalizes_zero_generation(self, verifier):
        original_atomic = evaluation._atomic_json
        def fail_summary(path, value, **kwargs):
            if path == self.summary:
                raise RuntimeError("before summary publish")
            return original_atomic(path, value, **kwargs)
        with mock.patch.object(common, "generate", side_effect=[generated("#### 1"), generated("#### 2"), generated("#### 3")]), mock.patch.object(evaluation, "_atomic_json", side_effect=fail_summary):
            with self.assertRaisesRegex(RuntimeError, "before summary"):
                self.evaluate()
        raw = self.raw.read_bytes()
        with mock.patch.object(common, "generate", side_effect=AssertionError("must not generate")) as generate:
            result = self.evaluate(resume=True)
        generate.assert_not_called()
        self.assertEqual(self.raw.read_bytes(), raw)
        self.assertEqual(result["verification"]["resumed_from_row"], 3)
        self.assertEqual(result["verification"]["rows_generated_this_invocation"], 0)
        self.assertEqual(json.loads(self.state.read_text())["status"], "completed")

    def test_completed_result_idempotent_without_generation_model_or_dataset(self, verifier):
        with mock.patch.object(common, "generate", return_value=generated()):
            original = self.evaluate()
        before = self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()
        verifier.reset_mock()
        class ExplosiveDataset:
            def __iter__(self):
                raise AssertionError("completed result must not access dataset")
        for resume in (False, True):
            with mock.patch.object(common, "generate", side_effect=AssertionError("no generation")):
                result = self.evaluate(resume=resume, dataset=ExplosiveDataset(), tokenizer=object())
            self.assertTrue(result["completed"])
            self.assertTrue(result["already_completed"])
            self.assertTrue(result["zero_generation"])
            self.assertEqual(result["rows_generated_this_invocation"], 0)
            self.assertEqual(result["accuracy"], original["accuracy"])
        verifier.assert_not_called()
        self.assertEqual(before, (self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()))
        self.summary.unlink()
        with self.assertRaisesRegex(ValueError, "missing its summary"):
            self.evaluate(resume=True)

    def test_completed_helper_is_read_only_and_detects_row_summary_identity_conflicts(self, verifier):
        info = evaluation.verification_protocol(self.manifest_path)
        self.assertIsNone(evaluation.completed_verification_result(self.raw, self.summary, frozen=info, context=self.context))
        with mock.patch.object(common, "generate", return_value=generated()):
            self.evaluate()
        original = self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()
        with mock.patch.object(common, "load_model", side_effect=AssertionError("model load")), mock.patch.object(full, "full_dataset", side_effect=AssertionError("dataset load")):
            done = evaluation.completed_verification_result(self.raw, self.summary, frozen=info, context=self.context)
        self.assertTrue(done["zero_generation"])
        self.assertEqual(original, (self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()))
        ctx = copy.deepcopy(self.context)
        ctx["experiment_identity"]["adapter_sha256"] = "different"
        with self.assertRaises(ValueError):
            evaluation.completed_verification_result(self.raw, self.summary, frozen=info, context=ctx)
        row = json.loads(self.raw.read_text().splitlines()[0])
        row["correct"] = False
        self.raw.write_bytes((json.dumps(row) + "\n").encode() + b"\n".join(original[0].splitlines()[1:]) + b"\n")
        with self.assertRaises(ValueError):
            evaluation.completed_verification_result(self.raw, self.summary, frozen=info, context=self.context)
        self.raw.write_bytes(original[0])
        changed = json.loads(original[1])
        changed["accuracy"] = .123
        self.summary.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            evaluation.completed_verification_result(self.raw, self.summary, frozen=info, context=self.context)

    def test_completed_legacy_summary_without_generation_alias_is_not_rewritten(self, verifier):
        with mock.patch.object(common, "generate", return_value=generated()):
            self.evaluate()
        legacy = json.loads(self.summary.read_text())
        legacy.pop("generation_seconds")
        self.summary.write_text(json.dumps(legacy))
        state = json.loads(self.state.read_text())
        import hashlib
        state["summary_sha256"] = hashlib.sha256(self.summary.read_bytes()).hexdigest()
        self.state.write_text(json.dumps(state))
        before = self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()
        with mock.patch.object(common, "generate", side_effect=AssertionError("no generation")):
            result = self.evaluate()
        self.assertEqual(result["generation_seconds"], legacy["total_generation_seconds"])
        self.assertEqual(result["verification"]["rows_generated_this_invocation"], 0)
        self.assertEqual(before, (self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()))

    def test_valid_summary_before_completed_state_publish_is_idempotent_no_rewrite(self, verifier):
        original_atomic = evaluation._atomic_json
        def fail_completed_state(path, value, **kwargs):
            if path == self.state and value.get("status") == "completed":
                raise RuntimeError("state publication interrupted")
            return original_atomic(path, value, **kwargs)
        with mock.patch.object(common, "generate", return_value=generated()), mock.patch.object(evaluation, "_atomic_json", side_effect=fail_completed_state):
            with self.assertRaisesRegex(RuntimeError, "state publication"):
                self.evaluate()
        original = self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()
        with mock.patch.object(common, "generate", side_effect=AssertionError("no gen")):
            result = self.evaluate()
        self.assertTrue(result["already_completed"])
        self.assertEqual(original, (self.raw.read_bytes(), self.summary.read_bytes(), self.state.read_bytes()))
        self.state.unlink()
        done = evaluation.completed_verification_result(self.raw, self.summary, frozen=evaluation.verification_protocol(self.manifest_path), context=self.context)
        self.assertTrue(done["already_completed"])
        self.assertFalse(self.state.exists())

    def test_lock_rejects_concurrent_writer_and_releases_after_failure(self, verifier):
        with evaluation._verification_writer_lock(self.root / "verification_state.lock"):
            with mock.patch.object(common, "generate") as generate, self.assertRaisesRegex(RuntimeError, "writer"):
                self.evaluate()
            generate.assert_not_called()
            self.assertFalse(self.state.exists())
        self.interrupt()
        with evaluation._verification_writer_lock(self.root / "verification_state.lock"):
            pass  # failure left no stale kernel lock; persistent inode is safe.

    def test_each_row_is_flushed_and_fsynced_before_next_generation(self, verifier):
        import os
        real_fsync = os.fsync
        persisted_counts = []
        def observe_fsync(fd):
            if self.raw.exists() and os.fstat(fd).st_ino == self.raw.stat().st_ino:
                raw = self.raw.read_bytes()
                self.assertTrue(raw.endswith(b"\n") or not raw)
                persisted_counts.append(len(raw.splitlines()))
            real_fsync(fd)
        with mock.patch.object(common, "generate", return_value=generated()), mock.patch.object(evaluation.os, "fsync", side_effect=observe_fsync):
            self.evaluate()
        self.assertEqual(persisted_counts, [1, 2, 3])

    def test_corrupt_sidecar_header_and_summary_path_refuse_without_repair(self, verifier):
        self.interrupt()
        raw = self.raw.read_bytes() + b"partial"
        self.raw.write_bytes(raw)
        original_state = self.state.read_bytes()
        for key, value in (("header_sha256", "bad"), ("status", "unknown"), ("schema_version", 999)):
            changed = json.loads(original_state)
            changed[key] = value
            self.state.write_text(json.dumps(changed))
            before = self.state.read_bytes()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate(resume=True)
            self.assertEqual(self.state.read_bytes(), before)
            self.assertEqual(self.raw.read_bytes(), raw)
        self.state.write_bytes(original_state)
        with self.assertRaisesRegex(ValueError, "header"):
            self.evaluate(resume=True, summary_path=self.root / "another-summary.json")
        self.assertEqual(self.raw.read_bytes(), raw)

    def test_existing_summary_with_in_progress_state_is_never_overwritten(self, verifier):
        self.interrupt()
        self.summary.write_text("partial or completed summary: preserve either")
        before = self.summary.read_bytes(), self.raw.read_bytes(), self.state.read_bytes()
        with mock.patch.object(common, "generate") as generate, self.assertRaises(ValueError):
            self.evaluate(resume=True)
        generate.assert_not_called()
        self.assertEqual(before, (self.summary.read_bytes(), self.raw.read_bytes(), self.state.read_bytes()))

    def test_header_present_missing_raw_or_only_half_line_can_restart(self, verifier):
        self.interrupt(count=0)
        # Simulate a crash after header publication but before raw creation.
        self.raw.unlink()
        with mock.patch.object(common, "generate", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.evaluate(resume=True)
        self.raw.write_bytes(b'{"sample_id": 0')
        with mock.patch.object(common, "generate", side_effect=[generated("#### 1"), generated("#### 2"), generated("#### 3")]):
            result = self.evaluate(resume=True)
        self.assertEqual(result["verification"]["resumed_from_row"], 0)
        self.assertEqual(result["correct"], 3)

    def test_resume_second_valid_prefix_and_none_prediction_remains_incorrect(self, verifier):
        with mock.patch.object(common, "generate", side_effect=[generated("no answer"), generated("#### 2"), RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.evaluate()
        with mock.patch.object(common, "generate", return_value=generated("#### 3")) as generate:
            result = self.evaluate(resume=True)
        generate.assert_called_once()
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["verification"]["resumed_from_row"], 2)

class TestOrdinaryScreen(unittest.TestCase):
    def setUp(self):
        temporary_root = common.ROOT / "outputs/peft_experiments/_patch_v3"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw, self.summary = self.root / "screen.jsonl", self.root / "summary.json"
        dataset, self.tokenizer, frozen = frozen_fixture()
        order = [2, 0]
        self.rows = [dataset[index] for index in order]
        selected = [frozen["rows"][index] for index in order]
        self.manifest = {"schema_version": 1, "scope": "screen", "expected_rows": 2, "samples": 2,
                         "sampling_seed": 3407, "dataset": {"name": "openai/gsm8k", "config": "main",
                         "split": "test", "num_rows": 3, "fingerprint": "mock-fingerprint"},
                         "ordered_sample_ids": order, "rows": selected,
                         "ordered_sample_ids_sha256": evaluation._hash_json(order),
                         "content_sha256": evaluation._hash_json(selected),
                         "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                         "truncation_rule": TRUNCATION_RULE, "max_new_tokens": 256, "enable_thinking": False,
                         "explicit_generation_kwargs": frozen["explicit_generation_kwargs"],
                         "tokenizer_identity": {"class": "FakeTokenizer", "pad_token_id": 0}}
        self.context = {"phase": "screen", "dataset_split": "test", "sample_ids": order,
                        "screen_manifest": self.manifest, "data_hash": self.manifest["content_sha256"],
                        "provenance": {"adapter_sha256": "experiment-a"}}

    def evaluate(self, **changes):
        args = {"model": object(), "tokenizer": self.tokenizer, "dataset": self.rows,
                "output_jsonl": self.raw, "summary_path": self.summary, "split": "test",
                "max_new_tokens": 256, "context": self.context}
        args.update(changes)
        return evaluation.evaluate_samples(**args)

    def test_screen_unified_generation_no_full_protocol_state_or_lock(self):
        # Numeric IDs are split-local. There is deliberately no TRAIN-ID
        # intersection check for an explicitly TEST-only screen manifest.
        self.context["train_ids"] = [2, 0]
        with mock.patch.object(evaluation, "verification_protocol", side_effect=AssertionError("no full protocol")), mock.patch.object(evaluation, "_verification_writer_lock", side_effect=AssertionError("no full lock")), mock.patch.object(common, "generate", side_effect=[generated("#### 3"), generated("#### 1")]) as generate:
            result = self.evaluate()
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["generation_seconds"], result["total_generation_seconds"])
        self.assertEqual(result["config"]["phase"], "screen")
        self.assertEqual(result["config"]["sample_ids"], [2, 0])
        self.assertFalse((self.root / "verification_state.json").exists())
        self.assertFalse((self.root / "verification_state.lock").exists())
        self.assertNotIn("verification", result)
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        self.assertTrue(evaluation.check_evaluation_rows(rows, result)["passed"])

    def test_screen_interruption_automatically_resumes_bound_prefix_and_repairs_tail(self):
        with mock.patch.object(common, "generate", side_effect=[generated("#### 3"), RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.evaluate()
        prefix = self.raw.read_bytes()
        self.assertFalse(self.summary.exists())
        self.raw.write_bytes(prefix + b'{"partial":')
        raw_before = self.raw.read_bytes()
        changed = copy.deepcopy(self.context)
        changed["provenance"]["adapter_sha256"] = "different-adapter"
        with mock.patch.object(common, "generate") as generate, self.assertRaisesRegex(ValueError, "binding"):
            self.evaluate(context=changed)
        generate.assert_not_called()
        self.assertEqual(self.raw.read_bytes(), raw_before)
        with mock.patch.object(evaluation, "_verification_writer_lock", side_effect=AssertionError("no full lock")), mock.patch.object(common, "generate", return_value=generated("#### 1")) as generate:
            result = self.evaluate()
        generate.assert_called_once()
        self.assertTrue(self.raw.read_bytes().startswith(prefix))
        self.assertEqual(len(self.raw.read_text().splitlines()), 2)
        self.assertEqual(result["resumed_from_row"], 1)
        self.assertEqual(result["rows_generated_this_invocation"], 1)
        self.assertEqual(result["correct"], 2)
        self.assertFalse((self.root / "verification_state.json").exists())
        self.assertFalse((self.root / "verification_state.lock").exists())

    def test_screen_complete_raw_without_summary_finalizes_with_no_model_or_generation(self):
        with mock.patch.object(common, "generate", return_value=generated()), mock.patch.object(evaluation, "_atomic_json", side_effect=RuntimeError("summary interrupted")):
            with self.assertRaisesRegex(RuntimeError, "summary interrupted"):
                self.evaluate()
        raw = self.raw.read_bytes()
        with mock.patch.object(common, "generate", side_effect=AssertionError("no generation")):
            result = self.evaluate(model=None, tokenizer=None, dataset=None)
        self.assertTrue(result["zero_generation"])
        self.assertEqual(result["resumed_from_row"], 2)
        self.assertEqual(result["rows_generated_this_invocation"], 0)
        self.assertEqual(self.raw.read_bytes(), raw)
        self.assertEqual(result["generation_seconds"], result["total_generation_seconds"])
        self.assertTrue(self.summary.exists())

    def test_completed_screen_is_read_only_idempotent_without_generation(self):
        self.context["experiment_identity"] = {"config_hash": "model-a"}
        with mock.patch.object(common, "generate", return_value=generated()):
            original = self.evaluate()
        before = self.raw.read_bytes(), self.summary.read_bytes()
        class ExplosiveDataset:
            def __iter__(self):
                raise AssertionError("no dataset access")
        with mock.patch.object(common, "generate", side_effect=AssertionError("no generation")), mock.patch.object(evaluation, "_verification_writer_lock", side_effect=AssertionError("no lock")):
            done = self.evaluate(model=None, dataset=ExplosiveDataset(), tokenizer=None)
            done_from_none = self.evaluate(model=None, dataset=None, tokenizer=None)
        self.assertTrue(done_from_none["already_completed"])
        self.assertTrue(done["already_completed"])
        self.assertTrue(done["zero_generation"])
        self.assertEqual(done["accuracy"], original["accuracy"])
        self.assertEqual(before, (self.raw.read_bytes(), self.summary.read_bytes()))
        ctx = copy.deepcopy(self.context)
        ctx["provenance"]["adapter_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.evaluate(context=ctx)
        ctx = copy.deepcopy(self.context)
        ctx["experiment_identity"]["config_hash"] = "model-b"
        with self.assertRaisesRegex(ValueError, "experiment identity"):
            self.evaluate(model=None, tokenizer=None, dataset=None, context=ctx)

    def test_screen_rejects_conflicting_manifest_selection_or_fixed_length(self):
        mutations = [("expected_rows", 3), ("scope", "full"), ("prompt_rule", "changed"),
                     ("max_new_tokens", 128), ("enable_thinking", True), ("content_sha256", "wrong")]
        for key, value in mutations:
            ctx = copy.deepcopy(self.context)
            ctx["screen_manifest"][key] = value
            with self.subTest(key=key), mock.patch.object(common, "generate") as generate, self.assertRaises(ValueError):
                self.evaluate(context=ctx)
            generate.assert_not_called()
            self.assertFalse(self.raw.exists())
        with self.assertRaises(ValueError):
            self.evaluate(dataset=list(reversed(self.rows)))
        with self.assertRaises(ValueError):
            self.evaluate(max_new_tokens=16)

    def test_screen_rendered_prompt_must_match_manifest_before_generation(self):
        ctx = copy.deepcopy(self.context)
        ctx["screen_manifest"]["rows"][0]["chat_prompt_sha256"] = "wrong"
        ctx["screen_manifest"]["content_sha256"] = evaluation._hash_json(ctx["screen_manifest"]["rows"])
        ctx["data_hash"] = ctx["screen_manifest"]["content_sha256"]
        with mock.patch.object(common, "generate") as generate, self.assertRaisesRegex(ValueError, "rendered"):
            self.evaluate(context=ctx)
        generate.assert_not_called()
        self.assertFalse(self.raw.exists())

    def test_screen_raw_summary_checker_rechecks_manifest_q_gt_prompt_and_alias(self):
        with mock.patch.object(common, "generate", return_value=generated()):
            summary = self.evaluate()
        rows = [json.loads(line) for line in self.raw.read_text().splitlines()]
        for key, value in (("question", "changed"), ("gt", "99"), ("prompt_tokens", 6)):
            changed = copy.deepcopy(rows)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluation.check_evaluation_rows(changed, summary)
        changed = copy.deepcopy(summary)
        changed.pop("generation_seconds")
        with self.assertRaisesRegex(ValueError, "generation_seconds"):
            evaluation.check_evaluation_rows(rows, changed)

if __name__ == "__main__":
    unittest.main()
