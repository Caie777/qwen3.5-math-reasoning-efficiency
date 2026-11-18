"""Deterministic, re-derivable split selection: disjointness, reproducibility, stratification."""
import unittest

from tests.evaluation.support import ROOT  # noqa: F401  (sys.path side effect)

from efficient_llm.core.benchmark import (
    ProtocolError, carve_pool, disjoint, permutation, selection_seed, seeded_select,
    stratified_select, train_dev_calibration_plans,
)
from efficient_llm.data.loaders import CALIBRATION_VERSION, build_calibration_pool


def math_rows(count=400):
    """Rows with (type, level) strata: 4 subjects x 5 levels, round robin."""
    subjects = ["Algebra", "Geometry", "Number Theory", "Counting & Probability"]
    levels = [f"Level {index}" for index in range(1, 6)]
    return [{"sample_id": index, "type": subjects[index % 4], "level": levels[index % 5]}
            for index in range(count)]


class DeterminismTests(unittest.TestCase):
    def test_permutation_is_stable_and_order_independent_of_time(self):
        first = permutation(500, 3407)
        second = permutation(500, 3407)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), list(range(500)))

    def test_different_seed_gives_different_permutation(self):
        self.assertNotEqual(permutation(500, 3407), permutation(500, 1))

    def test_selection_seed_depends_on_identity_not_call_order(self):
        self.assertEqual(selection_seed("gsm8k", 3407), selection_seed("gsm8k", 3407))
        self.assertNotEqual(selection_seed("gsm8k", 3407), selection_seed("math", 3407))
        self.assertIsInstance(selection_seed("gsm8k", 3407), int)

    def test_re_derivation_is_idempotent_after_reload(self):
        rows = [{"sample_id": index} for index in range(200)]
        first = seeded_select(rows, 20, 3407, dataset="gsm8k")
        second = seeded_select(rows, 20, 3407, dataset="gsm8k")
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 20)


class DisjointnessTests(unittest.TestCase):
    def test_train_dev_calibration_are_pairwise_disjoint(self):
        slices = train_dev_calibration_plans(list(range(1000)), 3407, dataset="gsm8k",
                                            train=256, dev=128, calibration=128)
        report = disjoint({"train": slices["train"], "dev": slices["dev"],
                           "calibration": slices["calibration"]})
        self.assertTrue(report["pairwise_disjoint"])
        self.assertEqual(report["counts"], {"train": 256, "dev": 128, "calibration": 128})
        self.assertEqual(len(set(slices["train"]) | set(slices["dev"]) | set(slices["calibration"])), 512)

    def test_slices_are_carved_in_declared_order_not_alphabetically(self):
        # Alphabetical order would put "calibration" first and give train the tail.
        tiny = carve_pool(10, {"train": 2, "dev": 3, "calibration": 1}, 3407, dataset="x")
        order = permutation(10, 3407, tag="x:pool")
        self.assertEqual(tiny["train"], order[0:2])
        self.assertEqual(tiny["dev"], order[2:5])
        self.assertEqual(tiny["calibration"], order[5:6])

    def test_growing_a_later_slice_never_moves_an_earlier_one(self):
        small = carve_pool(1000, {"train": 64, "dev": 32}, 3407, dataset="x")
        larger_dev = carve_pool(1000, {"train": 64, "dev": 64}, 3407, dataset="x")
        self.assertEqual(larger_dev["train"], small["train"])
        self.assertEqual(larger_dev["dev"][:32], small["dev"])

    def test_growing_train_shifts_dev_by_design_and_stays_disjoint(self):
        small = carve_pool(1000, {"train": 64, "dev": 32}, 3407, dataset="x")
        larger_train = carve_pool(1000, {"train": 128, "dev": 32}, 3407, dataset="x")
        self.assertEqual(larger_train["train"][:64], small["train"])
        self.assertFalse(set(larger_train["dev"]) & set(larger_train["train"]))

    def test_carve_pool_refuses_a_short_pool(self):
        with self.assertRaisesRegex(ProtocolError, "cannot supply"):
            carve_pool(10, {"train": 8, "dev": 8}, 3407, dataset="x")

    def test_disjoint_report_detects_overlap(self):
        report = disjoint({"a": [1, 2], "b": [2, 3]})
        self.assertFalse(report["pairwise_disjoint"])
        self.assertEqual(report["pairwise_overlap"]["a|b"], 1)


class StratificationTests(unittest.TestCase):
    def test_math_selection_covers_every_stratum_deterministically(self):
        rows = math_rows()
        chosen = stratified_select(rows, 64, 3407, stratify_by=("type", "level"), dataset="math")
        repeat = stratified_select(rows, 64, 3407, stratify_by=("type", "level"), dataset="math")
        self.assertEqual(chosen, repeat)
        strata = {(rows[index]["type"], rows[index]["level"]) for index in chosen}
        # Round robin over 20 strata with 64 picks must reach all of them.
        self.assertEqual(len(strata), 20)

    def test_stratified_prefix_is_stable_when_count_grows(self):
        rows = math_rows()
        small = stratified_select(rows, 32, 3407, stratify_by=("type", "level"), dataset="math")
        large = stratified_select(rows, 64, 3407, stratify_by=("type", "level"), dataset="math")
        self.assertEqual(large[:32], small)

    def test_stratification_balance_is_round_robin(self):
        rows = math_rows(400)
        chosen = stratified_select(rows, 20, 3407, stratify_by=("type", "level"), dataset="math")
        counts = {}
        for index in chosen:
            key = (rows[index]["type"], rows[index]["level"])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(set(counts.values()), {1})

    def test_missing_stratum_field_fails_loudly(self):
        with self.assertRaisesRegex(ProtocolError, "missing metadata fields"):
            stratified_select([{"sample_id": 1}], 1, 3407, stratify_by=("type",), dataset="math")

    def test_pipe_in_stratum_value_is_refused(self):
        with self.assertRaisesRegex(ProtocolError, "separator"):
            stratified_select([{"type": "a|b", "level": "1"}], 1, 3407,
                              stratify_by=("type", "level"), dataset="math")

    def test_too_many_requested_rows_is_an_error(self):
        with self.assertRaisesRegex(ProtocolError, "only"):
            stratified_select(math_rows(10), 50, 3407, stratify_by=("type",), dataset="math")


class CalibrationPoolTests(unittest.TestCase):
    def test_pool_is_reproducible(self):
        rows = [{"sample_id": index} for index in range(300)]
        first = build_calibration_pool(dataset="gsm8k", train_rows=rows, size=128, seed=3407)
        second = build_calibration_pool(dataset="gsm8k", train_rows=rows, size=128, seed=3407)
        self.assertEqual(first.sample_ids, second.sample_ids)
        self.assertEqual(first.pool_version, CALIBRATION_VERSION)
        self.assertEqual(len(set(first.sample_ids)), 128)
    def test_excluded_ids_never_reappear_in_a_pool(self):
        rows = [{"sample_id": index} for index in range(300)]
        first = build_calibration_pool(dataset="gsm8k", train_rows=rows, size=128, seed=3407)
        excluded = build_calibration_pool(dataset="gsm8k", train_rows=rows, size=128, seed=3407,
                                          exclude_ids=first.sample_ids[:32])
        # The exclusion changes the candidate indices, so the whole draw may be
        # re-derived; what must hold is that the excluded ids never reappear.
        self.assertFalse(set(excluded.sample_ids) & set(first.sample_ids[:32]))
        self.assertEqual(len(set(excluded.sample_ids)), 128)

    def test_pool_provenance_is_json_safe_and_states_its_source(self):
        import json

        pool = build_calibration_pool(dataset="math", train_rows=math_rows(), size=16, seed=3407,
                                      stratify_by=("type", "level"))
        body = pool.provenance()
        json.dumps(body, allow_nan=False)
        self.assertEqual(body["source_pool"], "train")
        self.assertEqual(body["strategy"], "stratified_from_train")
        self.assertEqual(len(body["content_sha256"]), 64)

    def test_pool_refuses_a_size_larger_than_the_training_pool(self):
        with self.assertRaisesRegex(ProtocolError, "exceeds"):
            build_calibration_pool(dataset="gsm8k", train_rows=[{"sample_id": 1}], size=8, seed=3407)


if __name__ == "__main__":
    unittest.main()
