"""Experiment-tree contracts: schema validity, no fabricated metrics, no machine paths.

These tests are the machine-readable form of the honesty rules the READMEs state:
a config that names a result, claims container verification, or embeds a local
absolute path must fail here rather than in review.
"""
from pathlib import Path
import json
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments import validate_configs as vc

EXPERIMENTS = REPO_ROOT / "experiments"
CONFIGS = sorted(EXPERIMENTS.glob("*/configs/*.json"))

#: Absolute paths that exist on this machine or in common operators' homes.
#: Committed files must never contain them; only placeholders/env vars are OK.
FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"/home/[A-Za-z0-9_.-]+/"),
    re.compile(r"/mnt/[a-zA-Z]/"),
    re.compile(r"/root/"),
    re.compile(r"/tmp/[A-Za-z0-9_]"),
)


class ConfigSchemaTest(unittest.TestCase):
    def test_there_are_configs_for_all_three_routes(self):
        self.assertGreaterEqual(len(CONFIGS), 3)
        routes = {path.parents[1].name for path in CONFIGS}
        self.assertEqual(routes, {"qwen35_0p8b", "qwen35_4b", "qwen35_9b"})

    def test_every_config_passes_the_schema(self):
        for path in CONFIGS:
            with self.subTest(config=str(path.relative_to(REPO_ROOT))):
                report = vc.validate_file(path)
                self.assertIsInstance(report["ok"], bool)

    def test_every_config_declares_not_run(self):
        for path in CONFIGS:
            with self.subTest(config=path.name):
                results = json.loads(path.read_text(encoding="utf-8"))["results"]
                self.assertEqual(results["status"], "not_run")
                self.assertIsNone(results["measured_at"])
                self.assertIsNone(results["run_id"])

    def test_no_config_carries_a_metric_value(self):
        for path in CONFIGS:
            payload = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(config=path.name):
                self.assertEqual([], list(vc._iter_metric_violations(payload)))

    def test_no_config_claims_container_verification(self):
        for path in CONFIGS:
            payload = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(config=path.name):
                self.assertIs(payload["quantization"]["verified_by_container"], False)

    def test_hardware_profile_matches_this_machine(self):
        for path in CONFIGS:
            hardware = json.loads(path.read_text(encoding="utf-8"))["hardware"]
            with self.subTest(config=path.name):
                self.assertEqual(hardware["n_gpu_layers"], 0)
                self.assertIs(hardware["gpu"], False)
                if "wsl2_memory_cap_kib" in hardware:
                    self.assertEqual(hardware["wsl2_memory_cap_kib"], 7_991_488)

    def test_4b_arms_reference_the_v1_protocol(self):
        for path in sorted((EXPERIMENTS / "qwen35_4b" / "configs").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(config=path.name):
                self.assertTrue(payload["benchmark"]["protocol_name"].startswith("benchmark-protocol-v1"))
                self.assertEqual(payload["benchmark"]["protocol_version"], 1)

    def test_tiers_are_real_declared_names(self):
        """A config's tier must be declared by the benchmark config it points at."""
        for path in CONFIGS:
            benchmark = json.loads(path.read_text(encoding="utf-8"))["benchmark"]
            config_path = benchmark.get("config_path")
            if not config_path:
                continue
            declared = vc._protocol_tiers(REPO_ROOT / config_path)
            with self.subTest(config=path.name):
                self.assertIn(benchmark["tier"], declared,
                              f"{path.name} tier {benchmark['tier']!r} not in {sorted(declared)}")

    def test_manifest_gating_depends_on_tier(self):
        """Smoke/integration stays runnable offline; standard/full need real manifests."""
        reasons = {}
        for path in CONFIGS:
            payload = json.loads(path.read_text(encoding="utf-8"))
            tier = payload["benchmark"].get("tier")
            blockers = vc.validate_file(path)["blocked"]
            reasons[path.name] = (tier, [b for b in blockers if "manifests" in b and "not generated" in b])

        smoke = {k: v for k, v in reasons.items() if v[0] == "smoke"}
        standard = {k: v for k, v in reasons.items() if v[0] == "standard"}
        self.assertTrue(smoke and standard, "need both a smoke and a standard config to compare")
        for name, (_, manifest_blocks) in smoke.items():
            with self.subTest(config=name):
                self.assertEqual([], manifest_blocks,
                                 "a smoke run must remain possible without generated manifests")
        for name, (_, manifest_blocks) in standard.items():
            with self.subTest(config=name):
                self.assertTrue(manifest_blocks,
                                "a standard run must be gated on generated manifests")

    def test_f16_arm_is_blocked_not_deleted(self):
        payload = json.loads((EXPERIMENTS / "qwen35_4b" / "configs"
                              / "4b-f16-reference-arm-001.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "blocked")
        self.assertIs(payload["quantization"]["expected_fits_7_6_gib"], False)
        self.assertGreater(payload["quantization"]["expected_bytes_approx"], 7_991_488 * 1024)

    def test_9b_placeholder_is_blocked_and_unreachable(self):
        payload = json.loads((EXPERIMENTS / "qwen35_9b" / "configs"
                              / "9b-placeholder-disabled-001.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "blocked")
        self.assertEqual(payload["family"], "placeholder")
        self.assertIs(payload["quantization"]["expected_fits_7_6_gib"], False)
        self.assertIsNone(payload["quantization"]["artifact_path_env"])
        self.assertIn("disabled", payload["quantization"]["method"])

    def test_byte_predictions_are_labelled_as_predictions(self):
        for path in CONFIGS:
            quantization = json.loads(path.read_text(encoding="utf-8"))["quantization"]
            if quantization.get("expected_bytes_approx") is not None:
                with self.subTest(config=path.name):
                    basis = quantization["expected_bytes_basis"].upper()
                    self.assertTrue("PREDICTED" in basis or "NOT MEASURED" in basis,
                                    "an unmeasured byte estimate must say so")


class ReadmeContractTest(unittest.TestCase):
    def test_every_readme_separates_done_notrun_future(self):
        for readme in sorted(EXPERIMENTS.glob("*/README.md")):
            text = readme.read_text(encoding="utf-8")
            with self.subTest(readme=readme.parent.name):
                self.assertIn("DONE", text)
                self.assertIn("NOT RUN", text)
                self.assertIn("FUTURE", text)

    def test_readmes_cite_files_that_exist(self):
        """Every relative markdown link must resolve: no dead evidence pointers."""
        # Markdown allows wrapping a destination in angle brackets
        # (`](<path with spaces.md>)`); strip them before resolving.
        pattern = re.compile(r"\]\(<?([^)#>]+?)>?(?:#[^)]*)?\)")
        for readme in sorted(EXPERIMENTS.glob("*/README.md")):
            for target in pattern.findall(readme.read_text(encoding="utf-8")):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                with self.subTest(readme=readme.parent.name, target=target):
                    self.assertTrue((readme.parent / target).exists(),
                                    f"dead link in {readme.name}: {target}")

    def test_committed_experiment_files_contain_no_machine_absolute_paths(self):
        offenders = []
        for path in list(EXPERIMENTS.rglob("*.json")) + list(EXPERIMENTS.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            for pattern in FORBIDDEN_PATH_PATTERNS:
                for match in pattern.finditer(text):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}: {match.group(0)}")
        self.assertEqual([], offenders, "machine-specific paths must not be committed")

    def test_readmes_do_not_claim_the_4b_or_9b_models_ran(self):
        four_b = (EXPERIMENTS / "qwen35_4b" / "README.md").read_text(encoding="utf-8")
        nine_b = (EXPERIMENTS / "qwen35_9b" / "README.md").read_text(encoding="utf-8")
        self.assertIn("NOT RUN", four_b)
        self.assertIn("未执行", four_b)
        self.assertIn("DISABLED", nine_b.upper())
        # A 0.8B number must never be presented as a 4B result.
        self.assertNotIn("39.80", four_b)
        self.assertNotIn("525/1319", four_b)

    def test_0p8b_readme_facts_match_the_frozen_summary(self):
        """Spot-check the transcribed numbers against results/peft_research_summary.json."""
        summary = json.loads((REPO_ROOT / "results/peft_research_summary.json").read_text(encoding="utf-8"))
        readme = (EXPERIMENTS / "qwen35_0p8b" / "README.md").read_text(encoding="utf-8")
        for key in ("A", "E", "G"):
            model = summary["models"][key]
            with self.subTest(model=key):
                self.assertIn(f"{model['correct']}/{model['total']}", readme)
                self.assertIn(f"{model['accuracy'] * 100:.2f}%", readme)
                self.assertIn(f"{model['parameters']:,}", readme)


class ValidatorBehaviourTest(unittest.TestCase):
    """The validator must reject bad configs, not merely accept good ones."""

    def _base(self):
        return json.loads((EXPERIMENTS / "qwen35_4b" / "configs"
                           / "4b-q4km-rebaseline-001.json").read_text(encoding="utf-8"))

    def _validate(self, payload):
        return vc.validate_config(payload, source=REPO_ROOT / "experiments/x/configs/x.json")

    def test_rejects_non_null_metric(self):
        payload = self._base()
        payload["report"] = {"gsm8k_accuracy": 0.42}
        with self.assertRaisesRegex(vc.ConfigError, "non-null metric"):
            self._validate(payload)

    def test_rejects_results_with_measured_numbers(self):
        payload = self._base()
        payload["results"] = {"status": "done", "measured_at": "2026-01-01"}
        with self.assertRaisesRegex(vc.ConfigError, "not_run"):
            self._validate(payload)

    def test_rejects_container_verification_claim(self):
        payload = self._base()
        payload["quantization"]["verified_by_container"] = True
        with self.assertRaisesRegex(vc.ConfigError, "verified_by_container"):
            self._validate(payload)

    def test_rejects_unknown_keys_and_wrong_types(self):
        cases = [("typo_key", 1), ("family", "made_up"), ("status", "done"),
                 ("schema_version", "1"), ("kind", "other")]
        for key, value in cases:
            payload = self._base()
            payload[key] = value
            with self.subTest(key=key), self.assertRaises(vc.ConfigError):
                self._validate(payload)

    def test_rejects_gpu_layers_or_gpu_enabled(self):
        payload = self._base()
        payload["hardware"]["n_gpu_layers"] = 33
        with self.assertRaisesRegex(vc.ConfigError, "n_gpu_layers"):
            self._validate(payload)
        payload = self._base()
        payload["hardware"]["gpu"] = True
        with self.assertRaisesRegex(vc.ConfigError, "gpu"):
            self._validate(payload)

    def test_reports_missing_protocol_file_as_blocked(self):
        payload = self._base()
        payload["benchmark"]["config_path"] = "configs/benchmark/does-not-exist.json"
        report = self._validate(payload)
        self.assertFalse(report["ok"])
        self.assertTrue(any("not found" in item for item in report["blocked"]))

    def test_cli_entrypoint_runs_clean(self):
        self.assertEqual(0, vc.main(["-v"]))


if __name__ == "__main__":
    unittest.main()
