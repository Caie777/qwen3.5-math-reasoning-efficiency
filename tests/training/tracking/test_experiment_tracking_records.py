"""Collector tests: all temporary writes stay in the integration scratch tree."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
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
import efficient_llm.training.tracking.records as records  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402

SCRATCH = records.ROOT / "outputs/peft_experiments/_mlflow_integration_v1"

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")

def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

class CollectorTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="records-", dir=SCRATCH)
        self.root = Path(self.tmp.name)
        self.outputs = self.root / "outputs/peft_experiments"
        self.outputs.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def experiment(self, name="experiment", stage_id=None, failed=False, saved=True):
        path = self.outputs / name
        config = {"method": "vanilla", "rank": 8, "guided_rank": 0, "max_new_tokens": 256,
                  "base_identity": {"name_or_path": "fixture", "config_sha256": "base-config"},
                  "config_hash": "fixture-config", "steps": 1, "seed": 3407}
        dump(path / "config.json", config)
        dump(path / "status.json", {"status": "failed" if failed else "completed"})
        provenance = {"base_identity": config["base_identity"], "source_files": {"fixture.py": {"sha256": "source"}},
                      "git_worktree_status": " M fixture.py", "tokenizer_identity": {"sha256": "tokenizer"}}
        if saved:
            adapter = path / "adapter"
            adapter.mkdir()
            (adapter / "adapter_model.safetensors").write_bytes(b"fixture weights: not deserialized")
            dump(adapter / "adapter_config.json", {"r": 8, "peft_type": "LORA"})
            provenance.update(adapter_sha256=records._file(adapter / "adapter_model.safetensors")["sha256"],
                              adapter_config_sha256=records._file(adapter / "adapter_config.json")["sha256"],
                              residual_sha256=None, residual_metadata_sha256=None)
            dump(path / "train_metrics.json", {"completed_steps": 1, "final_loss": 0.5})
        dump(path / "provenance.json", provenance)
        dump(path / "sampling.json", {"dataset_fingerprint": "dataset", "train_sample_ids": [1], "dev_sample_ids": [2]})
        if stage_id:
            dump(path / "stage.json", {"stage_id": stage_id})
        return path

    def dev(self, path, phase="screening"):
        question = "What is 1+1?"
        row = {"sample_id": 2, "question": question, "gt": "2", "pred": "2", "correct": True,
               "text": "#### 2", "prompt_sha256": hashlib.sha256(common.math_prompt(question).encode()).hexdigest(),
               "prompt_tokens": 10, "generated_tokens": 3, "latency_seconds": 1.,
               "limit_hit": False, "possible_truncation": False}
        rows = [row]
        summary = {**evaluation.summarize_rows(rows, max_new_tokens=256),
                   "config": {"phase": phase, "split": "train", "sample_ids": [2], "max_new_tokens": 256},
                   "context": {"dataset_split": "train", "dev_ids": [2], "train_ids": [1], "data_hash": "data"},
                   "data_hash": "data", "raw_sha256": records._hash(rows),
                   "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                   "truncation_rule": TRUNCATION_RULE}
        jsonl(path / "dev_eval.jsonl", rows)
        dump(path / "dev_summary.json", summary)
        return rows, summary

    def bykind(self, bundle, kind):
        return [r for r in bundle["records"] if r["kind"] == kind]

    def test_dev_completed_is_never_verified_full(self):
        path = self.experiment()
        self.dev(path)
        result = records.collect_experiment(path, root=self.root)
        row = self.bykind(result, "evaluation")[0]
        self.assertEqual(row["status"], "completed")
        self.assertFalse(row["verified_full_test"])
        self.assertEqual(row["evaluation_scope"], "dev")
        self.assertEqual(row["metrics"]["accuracy"], 1.)
        self.assertEqual(row["rows_metadata"][0]["sample_id"], 2)
        self.assertEqual(row["scope"], "synthetic")

    def test_stage_id_and_nonstage_content_identity_survive_prune(self):
        for stage in (None, "stable-stage"):
            path = self.experiment(name="stage" if stage else "old", stage_id=stage)
            before = [r for r in self.bykind(records.collect_experiment(path, root=self.root), "model") if r["training_id"]][0]
            shutil.rmtree(path / "adapter")
            after = [r for r in self.bykind(records.collect_experiment(path, root=self.root), "model") if r["training_id"]][0]
            self.assertEqual(before["id"], after["id"])
            self.assertEqual(after["checkpoint_status"], "missing")
            self.assertTrue(after["expected_files"]["adapter_model.safetensors"]["sha256"])
            if stage:
                self.assertEqual(before["id"], stage)

    def test_rename_does_not_change_content_model_id(self):
        path = self.experiment()
        before = records.collect_experiment(path, root=self.root)
        new = path.with_name("totally-different-rank-999")
        path.rename(new)
        after = records.collect_experiment(new, root=self.root)
        self.assertEqual([r["id"] for r in self.bykind(before, "model")], [r["id"] for r in self.bykind(after, "model")])

    def test_failed_training_without_saved_checkpoint_never_completed_model(self):
        path = self.experiment(failed=True, saved=False)
        bundle = records.collect_experiment(path, root=self.root)
        training = self.bykind(bundle, "training")[0]
        model = [r for r in self.bykind(bundle, "model") if r["training_id"]][0]
        self.assertEqual(training["status"], "failed")
        self.assertEqual(training["training_status"], "incomplete")
        self.assertEqual(model["checkpoint_status"], "incomplete")

    def test_saved_checkpoint_survives_dev_failure_semantics(self):
        path = self.experiment(failed=True)
        bundle = records.collect_experiment(path, root=self.root)
        training = self.bykind(bundle, "training")[0]
        model = [r for r in self.bykind(bundle, "model") if r["training_id"]][0]
        self.assertEqual(training["status"], "failed")
        self.assertEqual(training["training_status"], "completed")
        self.assertEqual(model["checkpoint_status"], "available")

    def test_corrupt_checkpoint_not_available(self):
        path = self.experiment()
        (path / "adapter/adapter_model.safetensors").write_bytes(b"changed")
        bundle = records.collect_experiment(path, root=self.root)
        self.assertTrue(any(r.get("checkpoint_status") == "corrupt" for r in bundle["records"]))
        self.assertTrue(any("mismatch" in w for w in bundle["warnings"]))

    def test_parent_exact_files_and_config_alias(self):
        parent = self.experiment("parent", stage_id="parent-stage")
        child = self.experiment("child", stage_id="child-stage")
        identity = {"files": {"adapter_model.safetensors": records._file(parent / "adapter/adapter_model.safetensors"),
                               "adapter_config.json": records._file(parent / "adapter/adapter_config.json"),
                               "experiment_config.json": records._file(parent / "config.json"),
                               "provenance.json": records._file(parent / "provenance.json")}}
        dump(child / "stage.json", {"stage_id": "child-stage", "parent_experiment": str(parent), "parent_adapter_identity": identity})
        model = next(r for r in records.collect_all(self.root)["records"] if r["id"] == "child-stage")
        self.assertEqual(model["parent_model_id"], "parent-stage")
        identity["files"]["adapter_model.safetensors"]["sha256"] = "wrong"
        dump(child / "stage.json", {"stage_id": "child-stage", "parent_experiment": str(parent), "parent_adapter_identity": identity})
        model = next(r for r in records.collect_all(self.root)["records"] if r["id"] == "child-stage")
        self.assertIsNone(model["parent_model_id"])

    def test_no_rank_or_path_similarity_lineage(self):
        self.experiment("r8-parent", stage_id="parent-stage")
        child = self.experiment("r8-child", stage_id="child-stage")
        model = next(r for r in records.collect_experiment(child, root=self.root)["records"] if r["id"] == "child-stage")
        self.assertEqual(model["parent_model_id"], model["base_id"])

    def test_hook_stub_resume_completed_same_id(self):
        path = self.experiment(stage_id="hook-stage")
        context = {"phase": "screening", "dataset_split": "train"}
        before = records.collect_evaluation(path / "dev_eval.jsonl", path / "dev_summary.json", context, self.root, "running")
        stub = before["records"][0]
        self.assertEqual(stub["status"], "running")
        self.assertEqual(stub["active_pid"], os.getpid())
        self.dev(path)
        after = records.collect_evaluation(path / "dev_eval.jsonl", path / "dev_summary.json", context, self.root)
        self.assertEqual(after["records"][0]["id"], stub["id"])
        self.assertEqual(after["records"][0]["status"], "completed")

    def test_partial_tail_is_not_repaired_and_no_summary_is_incomplete(self):
        path = self.experiment()
        rows, _ = self.dev(path)
        (path / "dev_summary.json").unlink()
        raw = path / "dev_eval.jsonl"
        raw.write_bytes(raw.read_bytes() + b'{"partial":')
        before = raw.read_bytes()
        result = self.bykind(records.collect_experiment(path, root=self.root), "evaluation")[0]
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["verified_full_test"])
        self.assertEqual(raw.read_bytes(), before)

    def test_raw_or_summary_scoring_tamper_fails_closed(self):
        path = self.experiment()
        rows, summary = self.dev(path)
        rows[0]["correct"] = False
        jsonl(path / "dev_eval.jsonl", rows)
        summary["raw_sha256"] = records._hash(rows)
        dump(path / "dev_summary.json", summary)
        result = self.bykind(records.collect_experiment(path, root=self.root), "evaluation")[0]
        self.assertEqual(result["status"], "invalid")
        self.assertFalse(result["verified_full_test"])

    def test_stale_running_status_is_not_live_evidence(self):
        path = self.experiment()
        dump(path / "status.json", {"status": "running"})
        dump(path / ".attempt_owner.json", {"pid": 999999999})
        training = self.bykind(records.collect_experiment(path, root=self.root), "training")[0]
        self.assertEqual(training["status"], "incomplete")
        self.assertFalse(training["active_writer"])

    def test_full_label_does_not_upgrade_a_dev_summary(self):
        path = self.experiment()
        self.dev(path)
        output = path / "full_verification"
        output.mkdir()
        shutil.move(path / "dev_eval.jsonl", output / "eval.jsonl")
        shutil.move(path / "dev_summary.json", output / "summary.json")
        result = self.bykind(records.collect_experiment(path, root=self.root), "evaluation")[0]
        self.assertFalse(result["verified_full_test"])
        self.assertEqual(result["status"], "invalid")
        self.assertFalse((output / "verification_state.lock").exists())

    def test_collect_child_includes_proven_ancestor_nodes(self):
        parent = self.experiment("parent", stage_id="parent-stage")
        child = self.experiment("child", stage_id="child-stage")
        grandchild = self.experiment("grandchild", stage_id="grandchild-stage")
        dump(child / "stage.json", {"stage_id": "child-stage", "parent_experiment": str(parent)})
        dump(grandchild / "stage.json", {"stage_id": "grandchild-stage", "parent_experiment": str(child)})
        result = records.collect_experiment(grandchild, root=self.root)
        ids = {r["id"] for r in result["records"]}
        self.assertTrue({"parent-stage", "child-stage", "grandchild-stage"}.issubset(ids))
        models = self.bykind(result, "model")
        self.assertTrue(all(r.get("parent_model_id") is None or r["parent_model_id"] in ids for r in models))

    def test_relocated_adapter_resolves_original_stable_parent_by_fingerprint(self):
        parent = self.experiment("parent", stage_id="original-parent-stage")
        child = self.experiment("newchild", stage_id="new-child-stage")
        identity = {"files": {"adapter_model.safetensors": records._file(parent / "adapter/adapter_model.safetensors"),
                               "adapter_config.json": records._file(parent / "adapter/adapter_config.json"),
                               "experiment_config.json": records._file(parent / "config.json"),
                               "provenance.json": records._file(parent / "provenance.json")}}
        relocated = self.root / "external_disk/moved_adapter"
        relocated.parent.mkdir()
        shutil.move(parent / "adapter", relocated)
        dump(child / "stage.json", {"stage_id": "new-child-stage", "parent_experiment": str(relocated),
                                     "parent_adapter_identity": identity})
        for bundle in (records.collect_all(self.root), records.collect_experiment(child, root=self.root)):
            models = {r["id"]: r for r in self.bykind(bundle, "model")}
            self.assertEqual(models["new-child-stage"]["parent_model_id"], "original-parent-stage")
            self.assertEqual(models["original-parent-stage"]["checkpoint_status"], "missing")

    def test_relocated_ambiguous_fingerprint_requires_explicit_evidence(self):
        parent = self.experiment("parent", stage_id="parent-stage")
        self.experiment("twin", stage_id="twin-stage")
        child = self.experiment("child", stage_id="child-stage")
        identity = {"adapter_sha256": records._file(parent / "adapter/adapter_model.safetensors")["sha256"]}
        stage = {"stage_id": "child-stage", "parent_experiment": str(self.root / "missing-moved-adapter"),
                 "parent_adapter_identity": identity}
        dump(child / "stage.json", stage)
        bundle = records.collect_all(self.root)
        model = next(r for r in bundle["records"] if r["id"] == "child-stage")
        self.assertIsNone(model["parent_model_id"])
        self.assertTrue(any("ambiguous" in warning for warning in bundle["warnings"]))
        identity["stage_id"] = "parent-stage"
        dump(child / "stage.json", stage)
        model = next(r for r in records.collect_all(self.root)["records"] if r["id"] == "child-stage")
        self.assertEqual(model["parent_model_id"], "parent-stage")

    def test_duplicate_stage_id_different_weights_is_rejected(self):
        self.experiment("first", stage_id="duplicate-stage")
        second = self.experiment("second", stage_id="duplicate-stage")
        weights = second / "adapter/adapter_model.safetensors"
        weights.write_bytes(b"different but deliberately recorded checkpoint")
        provenance = json.loads((second / "provenance.json").read_text())
        provenance["adapter_sha256"] = records._file(weights)["sha256"]
        dump(second / "provenance.json", provenance)
        with self.assertRaisesRegex(ValueError, r"conflicting immutable model identity.*duplicate-stage.*adapter_model.safetensors.sha256"):
            records.collect_all(self.root)
        # Ancestor collection must reject a same-ID collision even before the
        # normal parent resolution would skip it as a self edge.
        dump(second / "stage.json", {"stage_id": "duplicate-stage", "parent_experiment": str(self.outputs / "first")})
        with self.assertRaisesRegex(ValueError, "conflicting immutable model identity"):
            records.collect_experiment(second, root=self.root)

    def test_duplicate_stage_id_different_base_is_rejected(self):
        self.experiment("first", stage_id="duplicate-stage")
        second = self.experiment("second", stage_id="duplicate-stage")
        provenance = json.loads((second / "provenance.json").read_text())
        provenance["base_identity"] = {"name_or_path": "different base", "config_sha256": "other"}
        dump(second / "provenance.json", provenance)
        with self.assertRaisesRegex(ValueError, "duplicate-stage.*base_identity"):
            records.collect_all(self.root)

    def test_identical_stage_copies_merge_all_source_paths(self):
        first = self.experiment("first", stage_id="copied-stage")
        second = self.experiment("second", stage_id="copied-stage")
        bundle = records.collect_all(self.root)
        models = [r for r in self.bykind(bundle, "model") if r["id"] == "copied-stage"]
        self.assertEqual(len(models), 1)
        self.assertIn(str(first / "config.json"), models[0]["source_paths"])
        self.assertIn(str(second / "config.json"), models[0]["source_paths"])
        self.assertEqual(models[0]["checkpoint_status"], "available")
        self.assertFalse(any("conflict" in warning for warning in bundle["warnings"]))

    def test_legal_list_metadata_and_scalar_training_ui(self):
        path = self.experiment()
        dump(path / "training_tokens.json", [{"sample_id": 1, "tokens": 10}])
        dump(path / "effective_sft_config.json", {"optim": "adamw_torch", "lr_scheduler_type": "constant",
                                                  "per_device_train_batch_size": 2, "gradient_accumulation_steps": 4})
        dump(path / "adapter/trainer_state.json", {"epoch": 0.5, "global_step": 1})
        result = records.collect_experiment(path, root=self.root)
        training = self.bykind(result, "training")[0]
        self.assertEqual(training["params"]["effective_batch_size"], 8)
        self.assertEqual(training["metrics"]["actual_epochs"], 0.5)
        self.assertEqual(training["metrics"]["optimizer_steps"], 1)
        self.assertEqual(training["snapshots"]["training_tokens.json"], [{"sample_id": 1, "tokens": 10}])
        self.assertFalse(any("training_tokens" in warning for warning in result["warnings"]))
        self.assertEqual(training["git_commit"], "unknown")
        self.assertEqual(training["created_at_source"], "source_config_mtime")
        model = next(r for r in self.bykind(result, "model") if r["training_id"])
        self.assertEqual(model["checkpoint_path_relative"], str((path / "adapter").relative_to(self.root)))

    def test_existing_verification_lock_is_observed_without_creating_new(self):
        import fcntl
        path = self.experiment()
        output = path / "full_verification"
        output.mkdir()
        raw = output / "eval.jsonl"
        raw.write_bytes(b"")
        lock = output / "verification_state.lock"
        with lock.open("wb") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            result = self.bykind(records.collect_experiment(path, root=self.root), "evaluation")[0]
            self.assertEqual(result["status"], "running")
            self.assertTrue(result["active_writer"])
        lock.unlink()
        records.collect_experiment(path, root=self.root)
        self.assertFalse(lock.exists())

    def test_current_full_results_reuse_pure_verification_checks(self):
        import gsm8k_full_benchmark as full
        roots = [records.ROOT / "outputs/peft_experiments" / name for name in (
            "vanilla-historical-r8-g0-s3407-6f405fb330fd",
            "vanilla-historical-r16-g0-s3407-6ee9317a9c60")]
        if not all((path / "full_verification/summary.json").is_file() for path in roots):
            self.skipTest("current full verification sources unavailable")
        for path in roots:
            with mock.patch.object(full, "full_dataset", side_effect=AssertionError("dataset forbidden")), \
                 mock.patch.object(evaluation, "completed_verification_result", side_effect=AssertionError("lock wrapper forbidden")):
                bundle = records.collect_experiment(path)
            result = next(r for r in self.bykind(bundle, "evaluation") if r["phase"] == "verification")
            self.assertEqual(result["status"], "verified", result["validation_errors"])
            self.assertTrue(result["verified_full_test"])
            self.assertEqual(result["total"], 1319)
            self.assertIsNone(result["created_at"])
            self.assertEqual(result["completed_at_source"], "source_summary_mtime")

    def test_historical_310_488_original_validators_without_model_or_dataset(self):
        source = records.ROOT / "outputs/gsm8k_full_v1"
        if not (source / "manifest.json").exists():
            self.skipTest("historical source artifacts not installed")
        import gsm8k_full_benchmark as full
        with mock.patch.object(full, "full_dataset", side_effect=AssertionError("dataset access forbidden")), \
             mock.patch.object(full, "load_method_model", side_effect=AssertionError("model load forbidden")), \
             mock.patch.object(evaluation, "completed_verification_result", side_effect=AssertionError("public lock helper forbidden")):
            result = records.collect_experiment(source)
        evals = self.bykind(result, "evaluation")
        self.assertEqual(sorted(r["correct"] for r in evals), [310, 488])
        self.assertTrue(all(r["status"] == "verified" and r["verified_full_test"] for r in evals))
        self.assertTrue(all(r["total"] == 1319 and len(r["rows_metadata"]) == 1319 for r in evals))
        historical_model = next(r for r in self.bykind(result, "model") if r.get("method") == "vanilla")
        self.assertIn("formal_v1/vanilla/adapter", historical_model["checkpoint_path"])
        json.dumps(result, allow_nan=False)

    def test_legacy_tamper_cannot_keep_verified(self):
        source = records.ROOT / "outputs/gsm8k_full_v1"
        if not (source / "manifest.json").exists():
            self.skipTest("historical source artifacts not installed")
        target = self.root / "outputs/gsm8k_full_v1"
        for filename in ("manifest.json", "base/eval_1319.jsonl", "base/summary.json", "base/provenance.json"):
            destination = target / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / filename, destination)
        raw = target / "base/eval_1319.jsonl"
        rows, _ = records._rows(raw)
        rows[0]["correct"] = not rows[0]["correct"]
        jsonl(raw, rows)
        result = records.collect_experiment(target, root=self.root)
        evals = self.bykind(result, "evaluation")
        self.assertEqual(evals[0]["status"], "invalid")
        self.assertFalse(evals[0]["verified_full_test"])

if __name__ == "__main__":
    unittest.main()
