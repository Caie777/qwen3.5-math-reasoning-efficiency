"""Synthetic TEST subsets and historical JSONL copies only; zero real inference."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.core.common as common  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_ground_truth, extract_prediction  # noqa: E402
from efficient_llm.training.evaluation_runner import check_evaluation_rows, summarize_rows  # noqa: E402
from efficient_llm.training.screening import prepare_screen_manifest, record_existing_eval, save_screen_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def text_digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

class TestRows(list):
    split = "test"
    _fingerprint = "synthetic-test-fingerprint"

class Tokenizer:
    name_or_path = "synthetic-tokenizer"
    chat_template = "synthetic chat template"
    pad_token_id, eos_token_id, bos_token_id, unk_token_id = 0, 2, 1, 3
    vocab_size = 300
    padding_side, truncation_side = "right", "right"

    def __len__(self):
        return 300

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return self.chat_template + " USER " + messages[0]["content"] + " ASSISTANT "

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(character) % 299 + 1 for character in text]}

class TestScreeningHelpers(unittest.TestCase):
    def setUp(self):
        parent = ROOT / "outputs/peft_experiments/_patch_v3"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="screen-unit-", dir=parent)
        self.root = Path(self.temporary.name)
        self.dataset = TestRows([{"sample_id": 100 + i, "question": f"问题 {i} plus one?",
                                 "answer": f"reasoning #### {i + 1}"} for i in range(18)])
        self.tokenizer = Tokenizer()
        self.manifest, self.selected = prepare_screen_manifest(self.dataset, self.tokenizer, samples=5, sampling_seed=13)

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, *, companions=False, final_newline=True, omit_prompt_hash=False):
        folder = self.root / "historical"
        folder.mkdir()
        path = folder / "eval_18.jsonl"
        full_manifest, _ = prepare_screen_manifest(self.dataset, self.tokenizer, samples=len(self.dataset), sampling_seed=3407)
        evidence = {row["sample_id"]: row for row in full_manifest["rows"]}
        rows = []
        # Intentionally NOT natural order: completeness is an ID-set property.
        ordered = list(reversed(self.dataset))[3:] + list(reversed(self.dataset))[:3]
        for index, source in enumerate(ordered):
            sid = source["sample_id"]
            gt = extract_ground_truth(source["answer"])
            text = f"The final is #### {gt}" if index % 3 else "Cannot answer."
            pred = extract_prediction(text)
            tokens = 256 if index % 4 == 0 else 12 + index
            latency = .3 + index / 20
            row = {"method": "lora", "sample_id": sid, "question": source["question"], "gt": gt,
                   "pred": pred, "correct": pred is not None and pred == gt, "text": text,
                   "prompt_tokens": evidence[sid]["prompt_tokens"], "generated_tokens": tokens,
                   "latency_seconds": latency, "tokens_per_second": tokens / latency,
                   "limit_hit": tokens == 256, "possible_truncation": tokens == 256,
                   "protocol_sha256": text_digest("historical FULL protocol, not subset hash")}
            if not omit_prompt_hash:
                row["prompt_sha256"] = evidence[sid]["prompt_sha256"]
            rows.append(row)
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if final_newline else ""))
        if companions:
            normalized = [{**row, "prompt_sha256": evidence[row["sample_id"]]["prompt_sha256"]} for row in rows]
            stats = summarize_rows(normalized, max_new_tokens=256)
            stats.pop("generation_seconds", None)  # The old full summary had no alias.
            summary = {**stats, "method": "lora", "sample_ids": sorted(row["sample_id"] for row in rows),
                       "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                       "truncation_rule": TRUNCATION_RULE, "max_new_tokens": 256,
                       "seed": 3407, "threads": 4, "device": "cpu", "dtype": "float32", "enable_thinking": False,
                       "protocol_sha256": rows[0]["protocol_sha256"]}
            summary["mean_generated_tokens"] = float(summary["mean_generated_tokens"])
            (folder / "summary.json").write_text(json.dumps(summary))
            provenance = {"method": "lora", "construction": {"method": "lora",
                "adapter_path": "/historical/formal_v1/vanilla/adapter", "adapter_sha256": text_digest("old-formal50-vanilla")},
                "protocol_sha256": rows[0]["protocol_sha256"],
                "model_generation_config": {"num_beams": 1, "num_return_sequences": 1, "pad_token_id": 0,
                                             "eos_token_id": 2, "temperature": .6, "do_sample": True},
                "tokenizer_identity": copy.deepcopy(self.manifest["tokenizer_identity"]),
                "chat_template_sha256": self.manifest["chat_template_sha256"],
                "model_identity": {"repo": "synthetic-base", "weights_sha256": text_digest("old-weights")}}
            (folder / "provenance.json").write_text(json.dumps(provenance))
            old_full = copy.deepcopy(full_manifest)
            old_full.update(scope="full", expected_rows=len(self.dataset),
                            ordered_sample_ids=[row["sample_id"] for row in self.dataset],
                            rows=[evidence[row["sample_id"]] for row in self.dataset],
                            protocol_sha256=rows[0]["protocol_sha256"],
                            model_generation_config=provenance["model_generation_config"])
            # The historical full protocol/content hash intentionally differs.
            old_full["content_sha256"] = digest(old_full["rows"])
            (self.root / "manifest.json").write_text(json.dumps(old_full))
        return path, rows

    def record(self, path, *, dataset=True, namespace="g1", provenance=None):
        out = self.root / namespace / "screen"
        return record_existing_eval(path, self.manifest, self.selected, out / "eval.jsonl", out / "summary.json",
                                    dataset=self.dataset if dataset else None, provenance=provenance)

    def test_sampling_is_deterministic_prefix_stable_and_does_not_change_global_rng(self):
        before = np.random.get_state()
        manifest, selected = prepare_screen_manifest(self.dataset, self.tokenizer, samples=8, sampling_seed=13)
        indices = np.random.default_rng(13).permutation(len(self.dataset))
        self.assertEqual([row["sample_id"] for row in self.selected], [self.dataset[int(i)]["sample_id"] for i in indices[:5]])
        self.assertEqual([row["sample_id"] for row in selected][:5], self.manifest["ordered_sample_ids"])
        again, _ = prepare_screen_manifest(self.dataset, self.tokenizer, samples=8, sampling_seed=13)
        self.assertEqual(manifest, again)
        self.assertEqual(manifest["dataset"]["num_rows"], 18)
        self.assertEqual(manifest["scope"], "screen")
        self.assertNotEqual(self.manifest["ordered_sample_ids"], prepare_screen_manifest(self.dataset, self.tokenizer, samples=5, sampling_seed=14)[0]["ordered_sample_ids"])
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        json.dumps(manifest, allow_nan=False)

    def test_shared_manifest_authoritative_count_seed_ids_g1_g2_and_no_rewrite(self):
        path = self.root / "shared_subset.json"
        save_screen_manifest(self.manifest, path)
        before = path.read_bytes()
        # Omitted samples=128 would exceed this tiny dataset if it were honored.
        g1, rows1 = prepare_screen_manifest(self.dataset, self.tokenizer, manifest_path=path)
        g2, rows2 = prepare_screen_manifest(self.dataset, self.tokenizer, samples=1, sampling_seed=999, manifest_path=path)
        self.assertEqual(g1, g2)
        self.assertEqual(g2["expected_rows"], 5)
        self.assertEqual(g2["sampling_seed"], 13)
        self.assertEqual(rows1, rows2)
        save_screen_manifest(g2, path)
        self.assertEqual(path.read_bytes(), before)
        changed = copy.deepcopy(g2)
        changed["sampling_seed"] = 22
        with self.assertRaisesRegex(ValueError, "conflicts"):
            save_screen_manifest(changed, path)
        self.assertEqual(path.read_bytes(), before)

    def test_manifest_binds_dataset_gt_prompt_tokenizer_and_rejects_invalid_N(self):
        path = self.root / "shared.json"
        save_screen_manifest(self.manifest, path)
        changed = TestRows(copy.deepcopy(self.dataset))
        changed[0]["answer"] = "other reasoning #### 1"
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare_screen_manifest(changed, self.tokenizer, manifest_path=path)
        tokenizer = Tokenizer()
        tokenizer.chat_template = "different template"
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare_screen_manifest(self.dataset, tokenizer, manifest_path=path)
        for count in (0, 19, True, 2.5):
            with self.assertRaises(ValueError):
                prepare_screen_manifest(self.dataset, self.tokenizer, samples=count)
        train = TestRows(self.dataset)
        train.split = "train"
        with self.assertRaisesRegex(ValueError, "TEST"):
            prepare_screen_manifest(train, self.tokenizer, samples=3)

    def test_existing_unordered_complete_source_is_copied_without_model_generation_or_full_state(self):
        path, original = self.source(companions=True)
        source_bytes = path.read_bytes()
        with (mock.patch.object(common, "generate", side_effect=AssertionError("No generation")),
              mock.patch.object(common, "load_model", side_effect=AssertionError("No model")),
              mock.patch("efficient_llm.training.evaluation_runner.verification_protocol", side_effect=AssertionError("No full verification"))):
            summary = self.record(path, provenance={"experiment_dir": "new-g2-namespace", "adapter_sha256": "not-the-source"})
        rows = [json.loads(line) for line in (self.root / "g1/screen/eval.jsonl").read_text().splitlines()]
        by_id = {row["sample_id"]: row for row in original}
        self.assertEqual(rows, [by_id[sid] for sid in self.manifest["ordered_sample_ids"]])
        self.assertEqual(summary["correct"], sum(row["correct"] for row in rows))
        self.assertEqual(summary["generation_seconds"], summary["total_generation_seconds"])
        self.assertEqual(summary["generation_calls_this_recording"], 0)
        self.assertEqual(summary["existing_eval"]["source_method"], "lora")
        self.assertEqual(summary["existing_eval"]["source_construction"]["adapter_sha256"], text_digest("old-formal50-vanilla"))
        self.assertIn("NOT the target", summary["existing_eval"]["origin"])
        self.assertNotEqual(summary["existing_eval"]["source_protocol_sha256"], self.manifest["content_sha256"])
        self.assertTrue(summary["existing_eval"]["selected_tokenization_evidence_checked"])
        self.assertEqual(path.read_bytes(), source_bytes)
        self.assertFalse(any((self.root / "g1/screen").glob("*state*")))
        self.assertTrue(check_evaluation_rows(rows, summary)["passed"])

    def test_completed_existing_copy_is_idempotent_but_changed_source_sha_conflicts(self):
        path, rows = self.source()
        first = self.record(path)
        output = self.root / "g1/screen"
        before = {p.name: p.read_bytes() for p in output.iterdir()}
        with mock.patch.object(common, "generate", side_effect=AssertionError("No generation")):
            self.assertEqual(self.record(path), first)
        self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
        # Same predictions, changed source bytes/hash: never silently relabel an existing copy.
        path.write_text("\n".join(json.dumps(row, indent=None, separators=(",", ":")) for row in rows))
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.record(path)
        self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_nonprotocol_companion_annotations_do_not_conflict_with_completed_copy(self):
        path, _ = self.source(companions=True)
        first = self.record(path)
        output = self.root / "g1/screen"
        before = {p.name: p.read_bytes() for p in output.iterdir()}
        companion = path.parent / "provenance.json"
        value = json.loads(companion.read_text())
        value["unrelated_audit_note"] = "annotation only; not a changed model/protocol"
        companion.write_text(json.dumps(value))
        self.assertEqual(self.record(path), first)
        self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_interrupted_copy_cache_recovers_prefix_halfline_or_missing_files_without_generation(self):
        path, _ = self.source()
        baseline = self.record(path, namespace="baseline")
        expected_bytes = (self.root / "baseline/screen/eval.jsonl").read_bytes()
        expected_rows = [json.loads(line) for line in expected_bytes.splitlines()]
        partial = self.root / "interrupted/screen"
        partial.mkdir(parents=True)
        raw_path = partial / "eval.jsonl"
        raw_path.write_bytes(b"\n".join(json.dumps(row).encode() for row in expected_rows[:2]) + b'\n{"sample_id":')
        with mock.patch.object(common, "generate", side_effect=AssertionError("No generation")):
            restored = self.record(path, namespace="interrupted")
        self.assertEqual(restored["correct"], baseline["correct"])
        self.assertEqual([json.loads(line) for line in raw_path.read_text().splitlines()], expected_rows)
        summary_path = partial / "summary.json"
        stable_summary = summary_path.read_bytes()
        raw_path.unlink()  # An existing validated summary safely reconstructs missing raw.
        self.assertEqual(self.record(path, namespace="interrupted"), restored)
        self.assertEqual(summary_path.read_bytes(), stable_summary)
        raw_path.write_bytes(expected_bytes.splitlines(keepends=True)[0] + b'{"incomplete":')
        self.assertEqual(self.record(path, namespace="interrupted"), restored)
        self.assertEqual(summary_path.read_bytes(), stable_summary)
        summary_path.unlink()  # Complete raw alone is preserved, only summary is rebuilt.
        raw_before = raw_path.read_bytes()
        self.assertEqual(self.record(path, namespace="interrupted"), restored)
        self.assertEqual(raw_path.read_bytes(), raw_before)
        self.assertFalse(any(partial.glob("*state*")))

    def test_conflicting_complete_copy_prefix_is_never_overwritten(self):
        path, rows = self.source()
        by_id = {row["sample_id"]: row for row in rows}
        incorrect = copy.deepcopy(by_id[self.manifest["ordered_sample_ids"][0]])
        incorrect["text"] = "different completed prediction"
        output = self.root / "conflict/screen"
        output.mkdir(parents=True)
        raw_path = output / "eval.jsonl"
        raw_path.write_text(json.dumps(incorrect) + "\n")
        before = raw_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "prefix conflicts"):
            self.record(path, namespace="conflict")
        self.assertEqual(before, raw_path.read_bytes())
        self.assertFalse((output / "summary.json").exists())

    def test_missing_companions_and_missing_original_prompt_hash_are_reported_not_fatal(self):
        path, _ = self.source(omit_prompt_hash=True)
        summary = self.record(path, dataset=False)
        limits = summary["existing_eval"]["limitations"]
        self.assertTrue(any("No companion" in value for value in limits))
        self.assertTrue(any("derived from raw question" in value for value in limits))
        self.assertTrue(any("dataset was not supplied" in value for value in limits))
        self.assertIsNone(summary["existing_eval"]["source_construction"])
        self.assertEqual(summary["total"], 5)

    def test_full_source_without_final_newline_is_valid_but_partial_JSON_is_not(self):
        path, _ = self.source(final_newline=False)
        self.assertEqual(self.record(path)["total"], 5)
        path.write_bytes(path.read_bytes() + b'\n{"sample_id":')
        with self.assertRaises(ValueError):
            self.record(path, namespace="partial")
        self.assertFalse((self.root / "partial/screen/eval.jsonl").exists())

    def test_source_missing_duplicate_content_and_prompt_counts_fail_before_output(self):
        cases = ("missing", "duplicate", "question", "gt", "prompt_tokens", "prompt_sha256", "correct", "protocol_sha256")
        for kind in cases:
            folder = self.root / kind
            folder.mkdir()
            path, rows = self.source()
            modified = copy.deepcopy(rows)
            sid = self.manifest["ordered_sample_ids"][0]
            chosen = next(row for row in modified if row["sample_id"] == sid)
            if kind == "missing":
                modified.pop()
            elif kind == "duplicate":
                modified[-1] = copy.deepcopy(modified[0])
            elif kind == "question":
                chosen["question"] = "different question"
            elif kind == "gt":
                chosen["gt"] = "999"
            elif kind == "prompt_tokens":
                chosen["prompt_tokens"] += 1
            elif kind == "prompt_sha256":
                chosen["prompt_sha256"] = text_digest("wrong")
            elif kind == "correct":
                chosen["correct"] = not chosen["correct"]
            else:
                chosen["protocol_sha256"] = text_digest("wrong-protocol")
            path.write_text("\n".join(json.dumps(row) for row in modified) + "\n")
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.record(path, namespace=kind)
            self.assertFalse((folder / "screen/eval.jsonl").exists())
            # Remove only this test-created input before generating the next fixture.
            path.unlink()
            path.parent.rmdir()

    def test_present_companion_protocol_tokenizer_or_summary_conflicts_fail(self):
        path, _ = self.source(companions=True)
        prov_path = path.parent / "provenance.json"
        original = json.loads(prov_path.read_text())
        for field, value in (("chat_template_sha256", text_digest("wrong")), ("tokenizer_identity", {"class": "wrong"}),
                             ("model_generation_config", {"num_beams": 2})):
            prov_path.write_text(json.dumps({**original, field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.record(path, namespace=field)
        prov_path.write_text(json.dumps(original))
        summary_path = path.parent / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["correct"] += 1
        summary_path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "summary/raw"):
            self.record(path, namespace="wrong-summary")

    def test_available_source_manifest_input_hash_conflicts_are_checked(self):
        path, _ = self.source(companions=True)
        companion = self.root / "manifest.json"
        frozen = json.loads(companion.read_text())
        sid = self.manifest["ordered_sample_ids"][0]
        row = next(row for row in frozen["rows"] if row["sample_id"] == sid)
        row["input_ids_sha256"] = text_digest("different recorded token IDs")
        companion.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "known protocol conflict"):
            self.record(path)

    def test_shared_manifest_allows_g1_g2_recording_namespaces_without_target_adapters(self):
        path, _ = self.source()
        one = self.record(path, namespace="new-g1-without-adapter")
        two = self.record(path, namespace="new-g2-without-adapter")
        self.assertEqual(one["config"]["sample_ids"], two["config"]["sample_ids"])
        self.assertEqual(one["data_hash"], two["data_hash"])
        self.assertEqual(one["accuracy"], two["accuracy"])
        self.assertFalse((self.root / "new-g1-without-adapter/adapter").exists())

if __name__ == "__main__":
    unittest.main()
