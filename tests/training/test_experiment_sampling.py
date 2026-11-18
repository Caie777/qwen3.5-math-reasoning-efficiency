"""Synthetic TRAIN-only sampling units: no dataset/model downloads or execution."""
import copy
import hashlib
import json
import unittest

import numpy as np

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.sampling import ordered_id_sha256, sample_train_dev, subset_identity  # noqa: E402

class DatasetFixture(list):
    split = "train"
    _fingerprint = "synthetic-hf-fingerprint"

class ExperimentSamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sample_id": 1000 + i, "question": f"问题{i}", "answer": f"reason #### {i}",
                      "ignored_metadata": i} for i in range(100)]

    def sample(self, rows=None, **kwargs):
        defaults = {"seed": 3407, "train_samples": 30, "dev_samples": 10,
                    "calibration_samples": 6, "dev_pool_size": 20}
        return sample_train_dev(self.rows if rows is None else rows, **{**defaults, **kwargs})

    def test_exact_numpy_permutation_fixed_tail_and_calibration_prefix(self):
        result = self.sample()
        manifest = result["manifest"]
        permutation = np.random.default_rng(3407).permutation(100)
        self.assertEqual(manifest["train_pool_sample_ids"], [1000 + int(i) for i in permutation[:-20]])
        self.assertEqual(manifest["dev_pool_sample_ids"], [1000 + int(i) for i in permutation[-20:]])
        self.assertEqual(manifest["train_sample_ids"], manifest["train_pool_sample_ids"][:30])
        self.assertEqual(manifest["dev_sample_ids"], manifest["dev_pool_sample_ids"][:10])
        self.assertEqual(manifest["calibration_ids"], manifest["train_sample_ids"][:6])
        self.assertFalse(set(manifest["train_sample_ids"]) & set(manifest["dev_sample_ids"]))
        self.assertFalse(set(manifest["calibration_ids"]) & set(manifest["dev_pool_sample_ids"]))
        self.assertEqual(manifest["sampling_seed"], 3407)
        self.assertEqual(manifest["seed"], manifest["sampling_seed"])
        self.assertEqual(manifest["numpy_version"], np.__version__)
        self.assertEqual(manifest["bit_generator"], type(np.random.default_rng().bit_generator).__name__)
        self.assertEqual(manifest["permutation_sha256"], hashlib.sha256(permutation.astype("<u8").tobytes()).hexdigest())
        json.dumps(manifest, allow_nan=False)

    def test_prefix_stability_when_train_dev_calibration_sizes_change_independently(self):
        small = self.sample(train_samples=10, dev_samples=3, calibration_samples=2)["manifest"]
        large = self.sample(train_samples=60, dev_samples=19, calibration_samples=20)["manifest"]
        for key in ("train_pool_sample_ids", "dev_pool_sample_ids", "permutation_sha256", "train_pool_end_index"):
            self.assertEqual(small[key], large[key])
        self.assertEqual(small["train_sample_ids"], large["train_sample_ids"][:10])
        self.assertEqual(small["dev_sample_ids"], large["dev_sample_ids"][:3])
        self.assertEqual(small["calibration_ids"], large["calibration_ids"][:2])
        same_dev = self.sample(train_samples=70)["manifest"]
        self.assertEqual(same_dev["dev_sample_ids"], self.sample()["manifest"]["dev_sample_ids"])

    def test_sampling_seed_alias_and_pools_are_independent_of_training_global_seed(self):
        before = np.random.get_state()
        try:
            np.random.seed(11)
            first = self.sample(seed=3407)
            np.random.seed(29)
            second = self.sample(seed=3407)
            self.assertEqual(first, second)
            self.assertEqual(first["manifest"]["sampling_seed"], first["manifest"]["seed"])
            changed = self.sample(seed=3408)
            self.assertEqual(changed["manifest"]["sampling_seed"], 3408)
            self.assertNotEqual(first["manifest"]["permutation_sha256"], changed["manifest"]["permutation_sha256"])
        finally:
            np.random.set_state(before)

    def test_content_hash_exactly_matches_historical_default_json_and_ids_hash_compact(self):
        result = self.sample()
        rows = result["calibration_rows"]
        canonical = [{"sample_id": r["sample_id"], "question": r["question"], "answer": r["answer"]} for r in rows]
        expected = hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        identity = result["manifest"]["calibration_identity"]
        self.assertEqual(identity["content_sha256"], expected)
        self.assertEqual(identity["ordered_id_sha256"], ordered_id_sha256([r["sample_id"] for r in rows]))
        self.assertEqual(ordered_id_sha256([1, 2]), hashlib.sha256(b"[1,2]").hexdigest())
        changed = [{**r, "ignored_metadata": "changed"} for r in rows]
        self.assertEqual(subset_identity(rows), subset_identity(changed))
        self.assertNotEqual(subset_identity(rows)["content_sha256"], subset_identity(list(reversed(rows)))["content_sha256"])

    def test_seed_replay_global_rng_and_source_rows_unchanged(self):
        source = copy.deepcopy(self.rows)
        np.random.seed(33)
        before = np.random.get_state()
        first, second = self.sample(), self.sample()
        self.assertEqual(first, second)
        self.assertEqual(self.rows, source)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertNotEqual(first["manifest"]["permutation_sha256"], self.sample(seed=3408)["manifest"]["permutation_sha256"])
        first["train_rows"][0]["question"] = "changed"
        self.assertEqual(self.rows, source)

    def test_fingerprint_separate_from_content_hash_and_hf_metadata(self):
        rows = DatasetFixture(self.rows)
        hf = self.sample(rows)["manifest"]
        explicit = self.sample(rows, dataset_fingerprint="override")["manifest"]
        self.assertEqual(hf["dataset_fingerprint"], rows._fingerprint)
        self.assertEqual(explicit["dataset_fingerprint"], "override")
        self.assertEqual(hf["calibration_identity"], explicit["calibration_identity"])
        self.assertIsNone(self.sample()["manifest"]["dataset_fingerprint"])
        self.assertEqual(len(hf["dataset_content_sha256"]), 64)

    def test_raw_train_rows_get_original_position_ids_without_input_mutation(self):
        raw = [{"question": str(i), "answer": str(i)} for i in range(100)]
        result = self.sample(raw)
        self.assertTrue(all("sample_id" not in row for row in raw))
        for row in result["train_rows"]:
            self.assertEqual(row["sample_id"], int(row["question"]))

    def test_zero_dev_or_calibration_selection_has_valid_empty_identity(self):
        result = self.sample(dev_samples=0, calibration_samples=0)
        self.assertEqual(result["dev_rows"], [])
        self.assertEqual(result["calibration_rows"], [])
        self.assertEqual(result["manifest"]["calibration_identity"], subset_identity([]))
        self.assertEqual(result["manifest"]["dev_pool_size"], 20)

    def test_bounds_invalid_ids_and_test_split_fail_without_truncation(self):
        for kwargs in ({"train_samples": 81}, {"dev_samples": 21}, {"calibration_samples": 31},
                       {"dev_pool_size": 100}, {"dev_pool_size": 0}, {"train_samples": 0},
                       {"seed": -1}, {"seed": True}, {"split": "test"}, {"dataset_fingerprint": 12}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.sample(**kwargs)
        bad = copy.deepcopy(self.rows)
        bad[0].pop("sample_id")
        with self.assertRaisesRegex(ValueError, "mixed"):
            self.sample(bad)
        bad = copy.deepcopy(self.rows)
        bad[1]["sample_id"] = bad[0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            self.sample(bad)
        rows = DatasetFixture(self.rows)
        rows.split = "test"
        with self.assertRaisesRegex(ValueError, "split metadata"):
            self.sample(rows)

if __name__ == "__main__":
    unittest.main()
