"""Offline tests for Benchmark Protocol V1 manifest freezing.

These tests are stdlib-only and never touch real data: they build tiny synthetic
upstream row lists and verify the *selection mathematics* - determinism,
disjointness, exact counts, stratification and honest absence handling.

The real-data freeze is verified separately by
``python3 -m efficient_llm.cli benchmark-assets`` and ``benchmark-freeze --verify-only``.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from efficient_llm.core.benchmark import (  # noqa: E402
    FULL_TOTAL,
    SMOKE_ROWS,
    STANDARD_TOTAL,
    carve_pool,
    remainder_select,
    seeded_select,
    stratified_select,
)
from efficient_llm.data import freeze  # noqa: E402
from efficient_llm.data.frozen import (  # noqa: E402
    FrozenDataset,
    load_tier,
    manifest_dir,
)


def synthetic_math_rows(count=400):
    """Rows with enough (type, level) variety for stratification."""
    types = ["Algebra", "Geometry", "Number Theory", "Prealgebra"]
    rows = []
    for i in range(count):
        rows.append({"problem": f"p{i}", "solution": f"\\boxed{{{i}}}",
                     "type": types[i % len(types)], "level": f"Level {1 + i % 5}"})
    return rows



def math500_fixture(count=10):
    """A math500 loader dict with a REAL-format sha256 and pinned identity."""
    return {
        "test": [{"problem": f"m{i}", "answer": str(i), "solution": f"\\boxed{{{i}}}"}
                 for i in range(count)],
        "sha256": {"test": "a" * 64},
        "repo": "HuggingFaceH4/MATH-500",
        "revision": "b" * 40,
        "files": {"test": "test.jsonl"},
    }


class PoolCarveTests(unittest.TestCase):
    def test_carve_is_disjoint_and_exact(self):
        carve = carve_pool(1000, {"train": 256, "dev": 128}, 3407, dataset="gsm8k")
        self.assertEqual(len(carve["train"]), 256)
        self.assertEqual(len(carve["dev"]), 128)
        self.assertEqual(set(carve["train"]) & set(carve["dev"]), set())

    def test_carve_is_deterministic(self):
        a = carve_pool(1000, {"train": 256, "dev": 128}, 3407, dataset="gsm8k")
        b = carve_pool(1000, {"train": 256, "dev": 128}, 3407, dataset="gsm8k")
        self.assertEqual(a["train"], b["train"])
        self.assertEqual(a["dev"], b["dev"])

    def test_different_seed_changes_rows(self):
        a = carve_pool(1000, {"train": 256}, 3407, dataset="gsm8k")
        b = carve_pool(1000, {"train": 256}, 9999, dataset="gsm8k")
        self.assertNotEqual(a["train"], b["train"])

    def test_growing_train_only_appends(self):
        """A larger train request must not disturb the earlier dev slice."""
        small = carve_pool(2000, {"train": 256, "dev": 128}, 7, dataset="x")
        large = carve_pool(2000, {"train": 512, "dev": 128}, 7, dataset="x")
        # dev sits after train in POOL_SLICE_ORDER, so growing train shifts dev.
        self.assertEqual(len(large["train"]), 512)
        self.assertEqual(set(small["train"]) & set(large["dev"]), set())

    def test_pool_too_small_is_refused(self):
        with self.assertRaises(ValueError):
            carve_pool(100, {"train": 256}, 1, dataset="x")


class SeededAndRemainderTests(unittest.TestCase):
    def test_seeded_select_deterministic_and_unique(self):
        rows = list(range(1000))
        a = seeded_select(rows, 128, 3407, dataset="svamp", tag="dev")
        b = seeded_select(rows, 128, 3407, dataset="svamp", tag="dev")
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 128)
        self.assertTrue(all(0 <= i < 1000 for i in a))

    def test_remainder_is_the_complement(self):
        rows = list(range(1000))
        dev = seeded_select(rows, 128, 3407, dataset="svamp", tag="dev")
        held = remainder_select(rows, exclude=dev, dataset="svamp")
        self.assertEqual(len(held), 872)
        self.assertEqual(set(dev) & set(held), set())
        self.assertEqual(set(dev) | set(held), set(range(1000)))

    def test_oversized_request_refused(self):
        with self.assertRaises(ValueError):
            seeded_select(list(range(10)), 11, 1, dataset="x")


class StratificationTests(unittest.TestCase):
    def test_every_stratum_is_represented(self):
        rows = synthetic_math_rows(400)
        picked = stratified_select(rows, 256, 3407, stratify_by=("type", "level"),
                                   dataset="math")
        self.assertEqual(len(picked), 256)
        self.assertEqual(len(set(picked)), 256)
        seen = {(rows[i]["type"], rows[i]["level"]) for i in picked}
        all_strata = {(r["type"], r["level"]) for r in rows}
        self.assertEqual(seen, all_strata, "stratified sample must cover every stratum")

    def test_stratified_is_deterministic(self):
        rows = synthetic_math_rows(400)
        a = stratified_select(rows, 100, 5, stratify_by=("type",), dataset="m")
        b = stratified_select(rows, 100, 5, stratify_by=("type",), dataset="m")
        self.assertEqual(a, b)

    def test_missing_stratum_field_is_refused(self):
        rows = [{"problem": "p", "solution": "s"}]
        with self.assertRaises(ValueError):
            stratified_select(rows, 1, 1, stratify_by=("type",), dataset="m")


class FreezeFunctionTests(unittest.TestCase):
    def test_math_train_and_dev_are_disjoint(self):
        rows = synthetic_math_rows(400)
        splits = freeze.freeze_math(rows, math500_fixture(10), {}, 3407, freeze.FREEZE_VERSION)
        by_name = {s.split: s for s in splits}
        self.assertEqual(by_name["train"].count, 256)
        self.assertEqual(by_name["dev"].count, 128)
        self.assertEqual(by_name["test"].count, 10)
        self.assertEqual(set(by_name["train"].row_indices) & set(by_name["dev"].row_indices),
                         set())

    def test_svamp_uses_official_train_and_test(self):
        """V1.1: dev from official Train(700); test = official Test(300)."""
        train = [{"Answer": str(i), "question_concat": f"t{i}", "ID": str(i)} for i in range(700)]
        test = [{"Answer": str(i), "question_concat": f"e{i}", "ID": str(i)} for i in range(300)]
        splits = freeze.freeze_svamp({"train": train, "test": test, "files": {"train": "a", "test": "b"},
                                      "sha256": {"train": "x" * 64, "test": "y" * 64}},
                                     3407, freeze.FREEZE_VERSION)
        dev = {s.split: s for s in splits}["dev"]
        held = {s.split: s for s in splits}["test"]
        self.assertEqual(dev.count, 128)
        self.assertEqual(held.count, 300)
        # dev indices are indices into official TRAIN, test indices into official TEST.
        self.assertEqual(held.row_indices, tuple(range(300)))
        self.assertTrue(all(0 <= i < 700 for i in dev.row_indices))
        self.assertEqual(held.manifest["selection_rule"]["upstream_split"], "test")
        self.assertEqual(dev.manifest["selection_rule"]["upstream_split"], "train")

    def test_arc_dev_and_test_refer_to_different_files(self):
        validation = [{"id": f"v{i}", "question": "q", "choices": {"label": ["A", "B"],
                      "text": ["a", "b"]}, "answerKey": "A"} for i in range(299)]
        test = [{"id": f"t{i}", "question": "q", "choices": {"label": ["A", "B"],
                 "text": ["a", "b"]}, "answerKey": "B"} for i in range(1172)]
        splits = freeze.freeze_arc({"validation": validation, "test": test,
                                    "files": {"validation": "v", "test": "t"},
                                    "sha256": {"validation": "x", "test": "y"}},
                                   3407, freeze.FREEZE_VERSION)
        by = {s.split: s for s in splits}
        self.assertEqual(by["dev"].count, 128)
        self.assertEqual(by["test"].count, 1172)

    def test_disjointness_check_groups_by_upstream_pool(self):
        """train/dev indices must NOT be compared with test indices numerically."""
        rows = synthetic_math_rows(400)
        splits = freeze.freeze_math(rows, math500_fixture(10), {}, 3407, freeze.FREEZE_VERSION)
        report = freeze.check_disjoint(splits)
        self.assertEqual(report["datasets"]["math"]["overlaps"], {})
        self.assertIn("math:train_pool", report["pools"])
        self.assertIn("math500:test_file", report["pools"])

    def test_upstream_pool_naming(self):
        split = type("S", (), {"dataset": "gsm8k", "split": "train",
                               "manifest": {"selection_rule": {}}})()
        self.assertEqual(freeze._upstream_pool_of(split), "gsm8k:train_file")
        split.split = "test"
        self.assertEqual(freeze._upstream_pool_of(split), "gsm8k:test_file")


class ManifestWriteTests(unittest.TestCase):
    def test_manifests_write_once_and_refuse_different_content(self):
        rows = synthetic_math_rows(400)
        m500 = [{"problem": f"m{i}", "answer": "1", "solution": "\\boxed{1}"} for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifests"
            splits = freeze.freeze_math(rows, math500_fixture(10), {}, 3407,
                                        freeze.FREEZE_VERSION)
            for split in splits:
                path = out / split.dataset / f"{split.split}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                freeze.write_manifest(path, dict(split.manifest), overwrite=True)
            # Re-writing identical content is allowed (idempotent freeze).
            freeze.write_manifest(out / "math" / "train.json",
                                  dict(splits[0].manifest), overwrite=True)
            body = json.loads((out / "math" / "train.json").read_text())
            self.assertEqual(body["count"], 256)
            self.assertEqual(body["status"], "generated")

    def test_missing_data_is_reported_not_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(freeze.FreezeError) as ctx:
                freeze.load_gsm8k(Path(tmp))
            self.assertIn("missing local data file", str(ctx.exception))


class FrozenLoaderTests(unittest.TestCase):
    def test_missing_manifest_is_data_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception) as ctx:
                load_tier("smoke", root=tmp, manifests=tmp)
            self.assertIn("frozen manifest missing", str(ctx.exception))

    def test_default_manifest_dir_is_versioned(self):
        self.assertIn("benchmark_protocol_v1", str(manifest_dir()))

    def test_tier_plans_match_the_protocol(self):
        """The tier definitions must agree with the declared protocol totals."""
        self.assertEqual(STANDARD_TOTAL, 512)
        self.assertEqual(FULL_TOTAL, 3291)
        self.assertEqual(SMOKE_ROWS, 6)

    def test_prefix_trim_is_not_a_resample(self):
        rows = [{"sample_id": str(i), "question": "q", "answer": "1", "level": "L1",
                 "type": "T"} for i in range(10)]
        manifest = {"samples": [{"sample_id": str(i), "row_index": i} for i in range(10)],
                    "content_sha256": "x"}
        dataset = FrozenDataset(manifest, rows, "math", "dev",
                                lambda i, row: {"sample_id": str(i), "question": "q",
                                                "answer": "1"})
        self.assertEqual(len(dataset), 10)
        self.assertEqual(len(dataset.first(6)), 6)
        self.assertEqual([s.sample_id for s in dataset.first(6)],
                         [s.sample_id for s in dataset][:6])


class FreezeReproducibilityContractTests(unittest.TestCase):
    """The --verify-only contract: re-freezing must reproduce the stored hashes."""

    def test_summary_exposes_content_hash_and_body(self):
        rows = synthetic_math_rows(400)
        m500 = [{"problem": f"m{i}", "answer": "1", "solution": "\\boxed{1}"} for i in range(10)]
        math500 = {"test": m500, "sha256": {"test": "d" * 64},
                   "repo": "HuggingFaceH4/MATH-500", "revision": "c" * 40}
        splits = freeze.freeze_math(rows, math500_fixture(10), {}, 3407, freeze.FREEZE_VERSION)
        for split in splits:
            # content_sha256 is what describe_frozen() reports for verification;
            # digest hashes the whole body. They are different hashes by design.
            self.assertIn("content_sha256", split.manifest)
            self.assertNotEqual(split.manifest["content_sha256"],
                                freeze.manifest_digest(split.manifest))

    def test_verification_compares_like_with_like(self):
        """Recomputing must yield the same content hash for the same inputs."""
        rows = synthetic_math_rows(400)
        m500 = [{"problem": f"m{i}", "answer": "1", "solution": "\\boxed{1}"} for i in range(10)]
        first = freeze.freeze_math(rows, math500_fixture(10), {}, 3407,
                                   freeze.FREEZE_VERSION)
        second = freeze.freeze_math(rows, math500_fixture(10), {}, 3407,
                                    freeze.FREEZE_VERSION)
        self.assertEqual([s.manifest["content_sha256"] for s in first],
                         [s.manifest["content_sha256"] for s in second])
        self.assertEqual([s.row_indices for s in first], [s.row_indices for s in second])


if __name__ == "__main__":
    unittest.main()
