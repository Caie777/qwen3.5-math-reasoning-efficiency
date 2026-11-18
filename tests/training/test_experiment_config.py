"""Pure specification/identity/filesystem-policy units; no model/runtime imports."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.config import ExperimentSpec, OUTPUT_ROOT, ROOT, canonical_json, create_run_directory, experiment_id, resolve_spec, spec_hash  # noqa: E402

PATCH_ROOT = OUTPUT_ROOT / "_patch_v2"

class ExperimentConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PATCH_ROOT.mkdir(parents=True, exist_ok=True)

    def test_defaults_and_method_rank_resolution_are_not_algorithm_constants(self):
        vanilla = resolve_spec(ExperimentSpec())
        self.assertEqual((vanilla["rank"], vanilla["guided_rank"], vanilla["random_rank"], vanilla["alpha"]),
                         (8, 0, 8, 8.))
        self.assertEqual((vanilla["steps"], vanilla["train_samples"], vanilla["dev_samples"]), (25, 256, 64))
        tara = resolve_spec({"method": "tara", "rank": 13})
        self.assertEqual((tara["guided_rank"], tara["random_rank"], tara["alpha"]), (13, 0, 13.))
        hybrid = resolve_spec({"method": "hybrid", "rank": 13, "guided_rank": 5, "alpha": 52,
                               "steps": 7, "learning_rate": .003})
        self.assertEqual((hybrid["guided_rank"], hybrid["random_rank"], hybrid["peft_scaling"]), (5, 8, 4.))
        self.assertEqual(resolve_spec(hybrid), hybrid)
        json.dumps(hybrid, allow_nan=False)

    def test_method_endpoint_semantics_and_invalid_parameters_fail_closed(self):
        bad = [{"method": "hybrid"}, {"method": "hybrid", "guided_rank": 0},
               {"method": "hybrid", "guided_rank": 8}, {"method": "tara", "guided_rank": 2},
               {"method": "vanilla", "guided_rank": 1}, {"rank": 0}, {"rank": True},
               {"rank": 2.5}, {"alpha": 0}, {"learning_rate": float("nan")},
               {"alpha": float("inf")}, {"seed": -1}, {"steps": 0},
               {"dev_samples": 1025}, {"train_samples": 5, "calibration_samples": 6},
               {"max_seq_len": 1}, {"calibration_max_seq_len": 1}, {"phase": "auto-test"},
               {"method": "unknown"}, {"mystery": 1}, {"placement": "unknown"}]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                resolve_spec(fields)

    def test_explicit_targets_default_to_custom_and_reject_ambiguities(self):
        resolved = resolve_spec({"target_modules": ["q_proj", "v_proj"]})
        self.assertEqual(resolved["placement"], "custom")
        for fields in ({"placement": "custom"}, {"target_modules": ["q_proj", "q_proj"]},
                       {"placement": "mlp", "target_modules": ["q_proj"]}, {"target_modules": "q_proj"}):
            with self.assertRaises(ValueError):
                resolve_spec(fields)

    def test_canonical_hash_and_id_cover_artifact_runtime_bindings(self):
        base = {"method": "hybrid", "guided_rank": 3, "guided_artifact": "artifact"}
        first = resolve_spec(base, artifact_identity={"weights_sha256": "a" * 64},
            resolved_targets=["model.layers.1.q_proj", "model.layers.0.q_proj"],
            sampling_identity={"content_sha256": "b" * 64, "seed": 3407},
            base_identity={"revision": "base-r1"})
        reversed_order = resolve_spec(dict(reversed(list(base.items()))),
            artifact_identity={"weights_sha256": "a" * 64},
            resolved_targets=list(reversed(first["resolved_target_modules"])),
            sampling_identity={"seed": 3407, "content_sha256": "b" * 64},
            base_identity={"revision": "base-r1"})
        self.assertEqual(spec_hash(first), spec_hash(reversed_order))
        self.assertTrue(experiment_id(first).endswith(spec_hash(first)[:12]))
        changes = [resolve_spec(first, artifact_identity={"weights_sha256": "c" * 64}),
                   resolve_spec(first, resolved_targets=["other.module"]),
                   resolve_spec(first, sampling_identity={"content_sha256": "changed"}),
                   resolve_spec(first, base_identity={"revision": "base-r2"}),
                   resolve_spec({**first, "steps": first["steps"] + 1})]
        for changed in changes:
            self.assertNotEqual(spec_hash(first), spec_hash(changed))
        self.assertEqual(spec_hash(first), spec_hash(json.loads(canonical_json(first))))

    def test_resolution_does_not_alias_or_modify_input_bindings(self):
        source = {"target_modules": ["q_proj"]}
        binding = {"rows": [{"id": 3}]}
        original = copy.deepcopy(source)
        resolved = resolve_spec(source, sampling_identity=binding)
        resolved["target_modules"].append("other")
        resolved["sampling_identity"]["rows"][0]["id"] = 99
        self.assertEqual(source, original)
        self.assertEqual(binding["rows"][0]["id"], 3)
        for identity in ({1: "not JSON keys"}, {"bad": float("nan")}, {"bad": Path("x")}):
            with self.assertRaises(ValueError):
                canonical_json(identity)

    def test_new_run_only_no_resume_or_overwrite(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PATCH_ROOT) as temporary:
            spec = resolve_spec(ExperimentSpec())
            run = create_run_directory(spec, temporary)
            self.assertTrue(run.is_dir())
            self.assertEqual(run.name, experiment_id(spec))
            marker = run / "fixture.json"
            marker.write_text('{"unchanged":true}')
            with self.assertRaises(FileExistsError):
                create_run_directory(spec, temporary)
            self.assertEqual(marker.read_text(), '{"unchanged":true}')

    def test_guided_run_requires_bound_artifact_and_verification_cannot_start_run(self):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PATCH_ROOT) as temporary:
            plan = resolve_spec({"method": "tara"})
            with self.assertRaisesRegex(ValueError, "Bind"):
                create_run_directory(plan, temporary)
            bound = resolve_spec({**plan, "guided_artifact": str(Path(temporary) / "artifact")},
                                 artifact_identity={"sha256": "e" * 64})
            self.assertTrue(create_run_directory(bound, temporary).is_dir())
            verification = resolve_spec({"phase": "verification"})
            with self.assertRaisesRegex(ValueError, "screening-only"):
                create_run_directory(verification, temporary)
        with self.assertRaisesRegex(ValueError, "outputs/peft_experiments"):
            # Validation rejects this path before any directory can be created.
            create_run_directory(ExperimentSpec(), ROOT / "_not_an_experiment_output")

    def test_smoke_has_separate_hash_and_bounded_steps_dev_not_training_identity(self):
        spec = {"steps": 2, "dev_samples": 2, "train_samples": 32, "calibration_samples": 32}
        ordinary, smoke = resolve_spec(spec), resolve_spec({**spec, "smoke": True})
        self.assertNotEqual(spec_hash(ordinary), spec_hash(smoke))
        self.assertEqual(smoke["train_samples"], 32)
        self.assertEqual(smoke["calibration_samples"], 32)
        for changes in ({"steps": 3}, {"dev_samples": 3}, {"smoke": 1}, {"smoke": "true"}):
            with self.assertRaisesRegex(ValueError, "smoke"):
                resolve_spec({**spec, "smoke": True, **changes})
        default_cal = resolve_spec({"max_seq_len": 128})
        fallback_cal = resolve_spec({"max_seq_len": 128, "calibration_max_seq_len": None})
        self.assertEqual(default_cal["calibration_max_seq_len"], 384)
        self.assertEqual(fallback_cal["calibration_max_seq_len"], 128)
        self.assertNotEqual(spec_hash(default_cal), spec_hash(fallback_cal))

    def test_sampling_seed_dropout_checkpoint_flag_are_independent_hashed_fields(self):
        default = resolve_spec({})
        self.assertEqual((default["seed"], default["sampling_seed"]), (3407, 3407))
        self.assertEqual(default["lora_dropout"], .05)
        self.assertIs(default["gradient_checkpointing"], True)
        training_seed_changed = resolve_spec({"seed": 17})
        self.assertEqual(training_seed_changed["sampling_seed"], 3407)
        sampling_seed_changed = resolve_spec({"sampling_seed": 9})
        self.assertEqual(sampling_seed_changed["seed"], 3407)
        for changed in (training_seed_changed, sampling_seed_changed,
                        resolve_spec({"lora_dropout": 0}), resolve_spec({"gradient_checkpointing": False})):
            self.assertNotEqual(spec_hash(default), spec_hash(changed))
            self.assertEqual(resolve_spec(changed), changed)
        for fields in ({"sampling_seed": -1}, {"sampling_seed": True}, {"sampling_seed": 1.5},
                       {"lora_dropout": -0.1}, {"lora_dropout": 1}, {"lora_dropout": True},
                       {"lora_dropout": float("inf")}, {"lora_dropout": float("nan")},
                       {"gradient_checkpointing": 1}, {"gradient_checkpointing": "false"}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                resolve_spec(fields)
        self.assertEqual(resolve_spec({"lora_dropout": .999})["lora_dropout"], .999)

    def test_new_parameters_do_not_drop_runtime_identity_bindings(self):
        bound = resolve_spec({"seed": 17, "sampling_seed": 3407, "lora_dropout": 0,
                              "gradient_checkpointing": False},
            resolved_targets=["model.layers.0.q_proj"],
            sampling_identity={"sampling_seed": 3407, "train_content_sha256": "a" * 64},
            base_identity={"revision": "test-base"})
        rebound = resolve_spec(json.loads(canonical_json(bound)))
        self.assertEqual(bound, rebound)
        self.assertEqual(experiment_id(bound), experiment_id(rebound))
        self.assertEqual(spec_hash(bound), spec_hash(rebound))

    def test_config_and_placement_import_without_torch(self):
        result = subprocess.run([sys.executable, "-B", "-c",
            "import sys; import efficient_llm.training.config, efficient_llm.training.placement; "
            "assert 'torch' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

if __name__ == "__main__":
    unittest.main()
