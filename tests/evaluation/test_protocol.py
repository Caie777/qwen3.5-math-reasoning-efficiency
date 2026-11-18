"""Protocol config loading, tier arithmetic and honesty of manifest status."""
import json
from pathlib import Path
import unittest

from tests.evaluation.support import ROOT

from efficient_llm.core.benchmark import (
    FULL_TOTAL, PROTOCOL_VERSION, STANDARD_TOTAL, ProtocolError, config_hash, load_protocol,
    manifest_report, sha256_json,
)

CONFIG_DIR = ROOT / "configs" / "benchmark"


class ProtocolLoadTests(unittest.TestCase):
    def test_all_five_configs_load(self):
        for name in ("v1", "smoke", "standard_v1", "full", "calibration_v1"):
            with self.subTest(config=name):
                protocol = load_protocol(CONFIG_DIR / f"{name}.json")
                self.assertEqual(protocol.protocol_version, PROTOCOL_VERSION)
                self.assertEqual(protocol.seed, 3407)
                self.assertEqual(sorted(protocol.dataset_names), ["arc_challenge", "gsm8k", "math", "svamp"])

    def test_split_policy_version_is_declared_and_enforced(self):
        protocol = load_protocol(CONFIG_DIR / "v1.json")
        self.assertEqual(protocol.split_policy["version"], "benchmark-protocol-v1_1")
        self.assertFalse(protocol.split_policy["re_randomise_between_runs"])
        self.assertTrue(protocol.split_policy["train_dev_disjoint"])
        self.assertEqual(protocol.split_policy["stratify_math_by"], ["type", "level"])

    def test_missing_split_policy_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            body = json.loads((CONFIG_DIR / "v1.json").read_text())
            del body["split_policy"]
            path = Path(directory) / "no-policy.json"
            path.write_text(json.dumps(body))
            with self.assertRaisesRegex(ProtocolError, "split_policy"):
                load_protocol(path)
            body["split_policy"] = {"version": "benchmark-protocol-v0"}
            path.write_text(json.dumps(body))
            with self.assertRaisesRegex(ProtocolError, "split_policy.version"):
                load_protocol(path)

    def test_tier_arithmetic_matches_spec(self):
        protocol = load_protocol(CONFIG_DIR / "v1.json")
        self.assertEqual(protocol.tier("smoke").total(protocol.dataset_names), 24)
        self.assertEqual(protocol.tier("standard").total(protocol.dataset_names), STANDARD_TOTAL)
        self.assertEqual(STANDARD_TOTAL, 512)
        full = protocol.tier("full")
        self.assertEqual(full.total(protocol.dataset_names), FULL_TOTAL)
        self.assertEqual(FULL_TOTAL, 3291)  # V1.1: official SVAMP Test is 300
        self.assertEqual(
            {name: full.rows_per_benchmark(name) for name in protocol.dataset_names},
            {"gsm8k": 1319, "math": 500, "svamp": 300, "arc_challenge": 1172},
        )

    def test_split_counts_match_spec(self):
        protocol = load_protocol(CONFIG_DIR / "v1.json")
        expected = {
            ("gsm8k", "train"): 256, ("gsm8k", "dev"): 128, ("gsm8k", "test"): 1319,
            ("math", "train"): 256, ("math", "dev"): 128, ("math", "test"): 500,
            ("svamp", "dev"): 128, ("svamp", "test"): 300,
            ("arc_challenge", "dev"): 128, ("arc_challenge", "test"): 1172,
        }
        actual = {(d, p.split): p.count for d in protocol.dataset_names for p in protocol.plans(d)}
        self.assertEqual(actual, expected)

    def test_math_is_stratified_by_type_and_level(self):
        protocol = load_protocol(CONFIG_DIR / "v1.json")
        for split in ("train", "dev"):
            plan = protocol.plan("math", split)
            self.assertEqual(plan.method, "stratified_sample")
            self.assertEqual(plan.stratified_by, ("type", "level"))

    def test_overlap_flags_are_declared(self):
        protocol = load_protocol(CONFIG_DIR / "v1.json")
        # V1.1: SVAMP dev comes from official Train and test IS official Test,
        # so the two are disjoint by construction.
        self.assertFalse(protocol.plan("svamp", "test").overlaps_dev)
        # MATH-500 is a curated subset of MATH test, and GSM8K test is historical.
        for dataset in ("gsm8k", "math", "arc_challenge"):
            self.assertIs(protocol.plan(dataset, "test").blind, False)
            self.assertTrue(protocol.plan(dataset, "test").historical_use)

    def test_calibration_pool_comes_only_from_train(self):
        protocol = load_protocol(CONFIG_DIR / "calibration_v1.json")
        for dataset in ("gsm8k", "math"):
            plan = protocol.plan(dataset, "calibration")
            self.assertEqual(plan.upstream_split, "train")
        self.assertEqual(protocol.plan("gsm8k", "calibration").count, 128)
        # Datasets without a training pool have no calibration split at all.
        self.assertEqual([p.split for p in protocol.plans("svamp")], ["dev", "test"])

    def test_config_hash_is_content_addressed_and_stable(self):
        first = load_protocol(CONFIG_DIR / "v1.json")
        second = load_protocol(CONFIG_DIR / "v1.json")
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(first.config_sha256, config_hash(json.loads((CONFIG_DIR / "v1.json").read_text())))
        self.assertEqual(len(second.sha256), 64)


class ProtocolRejectionTests(unittest.TestCase):
    def write(self, directory, body, name="bad.json"):
        path = Path(directory) / name
        path.write_text(json.dumps(body))
        return path

    def base(self):
        return json.loads((CONFIG_DIR / "v1.json").read_text())

    def test_floating_revision_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body["datasets"]["gsm8k"]["revision"] = "main"
            with self.assertRaisesRegex(ProtocolError, "floating ref"):
                load_protocol(self.write(directory, body))

    def test_unknown_keys_are_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body["surprise"] = 1
            with self.assertRaisesRegex(ProtocolError, "unknown keys"):
                load_protocol(self.write(directory, body))

    def test_explicit_status_must_cover_every_split(self):
        """When a config DOES declare status, it must be complete and valid.

        Real configs omit the map entirely and let it be probed from disk; a
        hand-written map is still validated so it can never under-report.
        """
        import tempfile

        splits = {"gsm8k:train", "gsm8k:dev", "gsm8k:test", "math:train", "math:dev",
                  "math:test", "svamp:dev", "svamp:test", "arc_challenge:dev", "arc_challenge:test"}
        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body["manifest_status"] = {key: "not_generated" for key in splits}
            del body["manifest_status"]["math:test"]
            with self.assertRaisesRegex(ProtocolError, "missing"):
                load_protocol(self.write(directory, body))

        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body["manifest_status"] = {key: "not_generated" for key in splits}
            body["manifest_status"]["math:test"] = "frozen"
            with self.assertRaisesRegex(ProtocolError, "not in"):
                load_protocol(self.write(directory, body))

    def test_omitted_status_is_probed_from_disk(self):
        """No hand-written map => reality comes from the manifest directory."""
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body.pop("manifest_status", None)
            protocol = load_protocol(self.write(directory, body))
            self.assertEqual(set(protocol.manifest_status),
                             {f"{d}:{sp}" for d in protocol.dataset_names
                              for sp in (p.split for p in protocol.plans(d))})
            self.assertTrue(all(v in ("generated", "not_generated", "available")
                                for v in protocol.manifest_status.values()))

    def test_wrong_protocol_version_is_refused(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            body = self.base()
            body["protocol_version"] = "benchmark-protocol-v0"
            with self.assertRaisesRegex(ProtocolError, "protocol_version"):
                load_protocol(self.write(directory, body))

    def test_missing_config_file_is_a_clear_error(self):
        with self.assertRaisesRegex(ProtocolError, "not found"):
            load_protocol(CONFIG_DIR / "does_not_exist.json")


class ManifestReportTests(unittest.TestCase):
    def test_reports_reality_and_never_claims_frozen_without_a_file(self):
        """The report mirrors the disk: no manifest file => never "generated"."""
        report = manifest_report(load_protocol(CONFIG_DIR / "v1.json"))
        self.assertIn(report["manifest_status"], ("not_generated", "all_generated"))
        generated = []
        for dataset, body in report["datasets"].items():
            for split, entry in body["splits"].items():
                with self.subTest(dataset=dataset, split=split):
                    self.assertIn(entry["status"], ("not_generated", "generated"))
                    # A split may only be "generated" when its manifest exists.
                    self.assertEqual(entry["manifest_present"],
                                     entry["status"] == "generated")
                    if entry["status"] == "generated":
                        generated.append(f"{dataset}:{split}")
                    else:
                        self.assertIsNone(entry["materialised_count"])
        self.assertEqual(sorted(generated), sorted(report["generated_splits"]))

    def test_no_aggregate_score_is_ever_produced(self):
        report = manifest_report(load_protocol(CONFIG_DIR / "v1.json"))
        self.assertIsNone(report["aggregate_score"])
        self.assertIn("separately", report["aggregate_note"])
        text = json.dumps(report)
        self.assertNotIn('"accuracy"', text)

    def test_tiers_reflect_data_availability(self):
        """Tiers are blocked only while their manifests are missing."""
        report = manifest_report(load_protocol(CONFIG_DIR / "v1.json"))
        any_generated = bool(report["generated_splits"])
        for tier in report["tiers"].values():
            if any_generated:
                self.assertIn(tier["status"], ("runnable", "blocked_not_generated"))
            else:
                self.assertEqual(tier["status"], "blocked_not_generated")

    def test_sha256_json_is_order_independent(self):
        self.assertEqual(sha256_json({"a": 1, "b": 2}), sha256_json({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()
