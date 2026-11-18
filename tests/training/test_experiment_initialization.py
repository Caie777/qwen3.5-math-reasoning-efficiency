"""Tiny local PEFT/factor fixtures; preparation calibration is ALWAYS mocked."""
import copy
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.initialization as initialization  # noqa: E402
from efficient_llm.training.initialization import ARTIFACT_ROOT, GuidedInitializationError, import_guided_artifact, initialize_guided_random_lora, load_guided_artifact, prepare_guided_artifact, validate_guided_artifact  # noqa: E402
from efficient_llm.training.peft.factor_balance import balance_lora_factors_per_rank_l2  # noqa: E402

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

class TinyBase(nn.Module):
    def __init__(self, square=False):
        super().__init__()
        self.config = {"model_type": "custom", "_name_or_path": "toy-base"}
        self.first = nn.Linear(5, 5 if square else 4)
        self.second = nn.Linear(5 if square else 4, 5 if square else 4)

    def forward(self, x):
        return self.second(torch.tanh(self.first(x)))

def model(rank=3, alpha=3, square=False):
    return get_peft_model(TinyBase(square=square), LoraConfig(r=rank, lora_alpha=alpha,
                          lora_dropout=.4, target_modules=["first", "second"], bias="none"))

class TestExperimentInitialization(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(87)
        fixture_root = ARTIFACT_ROOT / "_patch_v2"
        fixture_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="unit-guided-", dir=fixture_root)
        self.root = Path(self.temporary.name)
        self.base = {"name_or_path": "toy-base", "commit": None}
        ids = [7, 9]
        self.cal = {"sample_ids": ids, "content_sha256": sha("two canonical rows"),
                    "ordered_id_sha256": hashlib.sha256(b"[7,9]").hexdigest(),
                    "seed": 3407, "calibration_max_seq_length": 384,
                    "train_pool_sample_ids": [7, 9, 11, 12], "forbidden_dev_ids": [8, 10]}
        self.source, self.source_pairs, self.source_scaling = self.source_checkpoint()

    def tearDown(self):
        self.temporary.cleanup()

    def source_checkpoint(self, *, label="source", rank=3, alpha=7.5, rslora=False,
                          training_seed=3407, sampling_seed=None):
        directory = self.root / label
        directory.mkdir()
        pairs, tensors = {}, {}
        for name, inputs in (("first", 5), ("second", 4)):
            a = torch.randn(rank, inputs) * 1e-3
            b = torch.randn(4, rank) * 1e3
            pairs[name] = {"A": a.clone(), "B": b.clone()}
            tensors[f"base_model.model.{name}.lora_A.weight"] = a
            tensors[f"base_model.model.{name}.lora_B.weight"] = b
        config = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none",
                  "use_rslora": rslora, "target_modules": ["first", "second"]}
        (directory / "adapter_config.json").write_text(json.dumps(config))
        save_file(tensors, str(directory / "adapter_model.safetensors"))
        # Deliberately NOT valid safetensors. Import must never read/use this.
        (directory / "tara_residual.safetensors").write_bytes(b"HISTORICAL RESIDUAL MUST NOT BE OPENED")
        files = {name: initialization._file_record(directory / name)
                 for name in ("adapter_config.json", "adapter_model.safetensors", "tara_residual.safetensors")}
        info = {"format_version": 1, "status": "complete", "kind": "TaRA initialization checkpoint",
                "adapter_name": "default", "target_modules": ["first", "second"],
                "base_model": self.base, "files": files,
                "metadata": {"cli": {"seed": training_seed, "max_seq_length": 384},
                             "calibration_metadata": {key: self.cal[key] for key in ("sample_ids", "content_sha256")}}}
        if sampling_seed is not None:
            info["metadata"]["cli"]["sampling_seed"] = sampling_seed
        (directory / "tara_checkpoint.json").write_text(json.dumps(info))
        receipt = self.root / (label + "-verified.json")
        receipt.write_text(json.dumps({"passed": True, "checkpoint_manifest": info}))
        return directory, pairs, alpha / (rank ** .5 if rslora else rank)

    def artifact(self, label="artifact", source=None):
        source = self.source if source is None else source
        return import_guided_artifact(source, self.root / label, expected_calibration_identity=self.cal,
                                      verification_path=self.root / (source.name + "-verified.json"), base_identity=self.base)

    def snapshot(self, wrapped):
        return ({name: value.clone() for name, value in wrapped.state_dict().items()},
                {layer: layer.training for layer in wrapped.modules()},
                [p.requires_grad for p in wrapped.parameters()],
                (torch.get_rng_state(), random.getstate(), np.random.get_state()))

    def assert_rng(self, state):
        torch.testing.assert_close(torch.get_rng_state(), state[0], rtol=0, atol=0)
        self.assertEqual(random.getstate(), state[1])
        current = np.random.get_state()
        self.assertEqual(current[0], state[2][0])
        np.testing.assert_array_equal(current[1], state[2][1])
        self.assertEqual(current[2:], state[2][2:])

    def assert_unchanged(self, wrapped, snapshot):
        state, training, requires, rng = snapshot
        for name, value in wrapped.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        self.assertEqual(training, {layer: layer.training for layer in wrapped.modules()})
        self.assertEqual(requires, [p.requires_grad for p in wrapped.parameters()])
        self.assert_rng(rng)

    def initialize(self, wrapped, artifact, rank, **kwargs):
        return initialize_guided_random_lora(wrapped, artifact, rank,
                   expected_calibration_identity=self.cal, expected_base_identity=self.base, **kwargs)

    def test_verified_import_canonicalizes_scaling_balances_and_never_reads_old_residual(self):
        before = {p.name: initialization._file_record(p) for p in self.source.iterdir()}
        real_open = Path.open
        def guarded_open(path, *args, **kwargs):
            if path == self.source / "tara_residual.safetensors":
                raise AssertionError("Historical residual must not be read")
            return real_open(path, *args, **kwargs)
        rng = initialization._rng()
        with mock.patch.object(Path, "open", guarded_open):
            artifact = self.artifact()
        self.assert_rng(rng)
        self.assertEqual({p.name for p in (self.root / "artifact").iterdir()},
                         {"guided_artifact.json", "guided_factors.safetensors"})
        self.assertEqual(artifact["metadata"]["canonical_scaling"], 1.)
        self.assertFalse(artifact["metadata"]["source"]["historical_residual_read_or_used"])
        for name, original in self.source_pairs.items():
            a, b = artifact["factors"][name]["A"], artifact["factors"][name]["B"]
            torch.testing.assert_close(b @ a, self.source_scaling * (original["B"] @ original["A"]), rtol=3e-6, atol=2e-6)
            torch.testing.assert_close(torch.linalg.vector_norm(a.double(), dim=1),
                                       torch.linalg.vector_norm(b.double(), dim=0), rtol=2e-7, atol=2e-7)
        self.assertEqual(before, {p.name: initialization._file_record(p) for p in self.source.iterdir()})
        again = load_guided_artifact(self.root / "artifact")
        self.assertEqual(artifact["identity"], again["identity"])
        self.assertEqual(artifact["metadata"], again["metadata"])

    def test_source_rslora_and_nonunit_alpha_are_absorbed_to_canonical_one(self):
        source, pairs, scaling = self.source_checkpoint(label="rs-source", rank=2, alpha=5., rslora=True)
        artifact = self.artifact(label="rs-artifact", source=source)
        for name, pair in pairs.items():
            actual = artifact["factors"][name]
            torch.testing.assert_close(actual["B"] @ actual["A"], scaling * (pair["B"] @ pair["A"]), rtol=3e-6, atol=2e-6)

    def test_rg_zero_is_bitwise_vanilla_noop_for_arbitrary_subset_without_artifact_io(self):
        wrapped = model(rank=5, alpha=8)
        wrapped.train()
        wrapped.base_model.model.first.eval()
        snapshot = self.snapshot(wrapped)
        with (mock.patch("efficient_llm.training.initialization.load_guided_artifact", side_effect=AssertionError("No artifact read")),
              mock.patch("efficient_llm.training.initialization.initialize_tara", side_effect=AssertionError("No calibration"))):
            report = initialize_guided_random_lora(wrapped, "/not/a/real/artifact", 0, target_modules=["first"])
        self.assertTrue(report["no_op"])
        self.assertEqual(report["random_rank"], 5)
        self.assertEqual(report["trainable_parameters_before"], report["trainable_parameters_after"])
        self.assert_unchanged(wrapped, snapshot)

    def test_partial_full_arbitrary_ranks_scaling_parameter_budget_and_linear_outputs(self):
        artifact = self.artifact()
        original_hash = artifact["identity"].copy()
        for rank, guided, alpha in ((1, 1, .5), (3, 3, 8), (5, 2, 7.3), (6, 3, 1.5)):
            wrapped = model(rank=rank, alpha=alpha).eval()
            inputs = torch.randn(2, 5)
            with torch.no_grad():
                expected_output = wrapped(inputs).clone()
            original = {name: value.clone() for name, value in wrapped.state_dict().items()}
            parameters = {name: id(value) for name, value in wrapped.named_parameters()}
            count = sum(value.numel() for value in wrapped.parameters())
            rng = initialization._rng()
            with mock.patch("efficient_llm.training.initialization.initialize_tara", side_effect=AssertionError("No recalibration")):
                report = self.initialize(wrapped, artifact, guided)
            self.assert_rng(rng)
            self.assertEqual(count, sum(value.numel() for value in wrapped.parameters()))
            self.assertEqual(parameters, {name: id(value) for name, value in wrapped.named_parameters()})
            self.assertEqual(report["trainable_parameters_before"], report["trainable_parameters_after"])
            self.assertFalse(report["historical_residual_used"])
            for canonical in ("first", "second"):
                layer = getattr(wrapped.base_model.model, canonical)
                a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
                prefix = f"base_model.model.{canonical}"
                torch.testing.assert_close(a[guided:], original[prefix + ".lora_A.default.weight"][guided:], rtol=0, atol=0)
                self.assertFalse(torch.count_nonzero(b[:, guided:]))
                self.assertTrue(a.requires_grad and b.requires_grad)
                pair = artifact["factors"][canonical]
                torch.testing.assert_close(layer.scaling["default"] * (b[:, :guided] @ a[:guided]),
                                           pair["B"][:, :guided] @ pair["A"][:guided], rtol=4e-6, atol=2e-6)
                component = layer.scaling["default"] * (b[:, :guided] @ a[:guided])
                torch.testing.assert_close(layer.base_layer.weight + component,
                                           original[prefix + ".base_layer.weight"], rtol=2e-6, atol=2e-6)
                torch.testing.assert_close(layer.base_layer.bias, original[prefix + ".base_layer.bias"], rtol=0, atol=0)
            with torch.no_grad():
                torch.testing.assert_close(wrapped(inputs), expected_output, rtol=3e-5, atol=3e-6)
            json.dumps(report, allow_nan=False)
        self.assertEqual(original_hash, load_guided_artifact(self.root / "artifact")["identity"])

    def test_full_guided_endpoint_is_canonical_balanced_tara_residual_semantics(self):
        artifact = self.artifact()
        wrapped = model(rank=3, alpha=3)
        originals = {name: value.clone() for name, value in wrapped.state_dict().items()}
        self.initialize(wrapped, artifact, 3)
        for name in ("first", "second"):
            layer = getattr(wrapped.base_model.model, name)
            pair = artifact["factors"][name]
            torch.testing.assert_close(layer.lora_A["default"].weight, pair["A"], rtol=0, atol=0)
            torch.testing.assert_close(layer.lora_B["default"].weight, pair["B"], rtol=0, atol=0)
            torch.testing.assert_close(layer.base_layer.weight,
                originals[f"base_model.model.{name}.base_layer.weight"] - pair["B"] @ pair["A"], rtol=0, atol=0)

    def test_explicit_subset_does_not_modify_unselected_adapter_or_base(self):
        artifact = self.artifact()
        wrapped = model(rank=4, alpha=8)
        untouched = copy.deepcopy(wrapped.base_model.model.second.state_dict())
        report = self.initialize(wrapped, artifact, 2, target_modules=["first"])
        self.assertEqual(len(report["modules"]), 1)
        for key, value in wrapped.base_model.model.second.state_dict().items():
            torch.testing.assert_close(value, untouched[key], rtol=0, atol=0)

    def test_tied_base_weights_rg_zero_noop_but_guided_explicitly_rejected(self):
        wrapped = model(rank=3, alpha=3, square=True)
        wrapped.base_model.model.second.base_layer.weight = wrapped.base_model.model.first.base_layer.weight
        snapshot = self.snapshot(wrapped)
        initialize_guided_random_lora(wrapped, None, 0)
        self.assert_unchanged(wrapped, snapshot)
        with self.assertRaisesRegex(GuidedInitializationError, "guided_shared_base_weights_unsupported"):
            self.initialize(wrapped, None, 1)
        self.assert_unchanged(wrapped, snapshot)
        wrapped.base_model.model.second.lora_A["default"].weight = wrapped.base_model.model.first.lora_A["default"].weight
        with self.assertRaisesRegex(GuidedInitializationError, "shared_adapter_factors_unsupported"):
            initialize_guided_random_lora(wrapped, None, 0)

    def test_rank_target_and_calibration_compatibility_never_silently_reduced(self):
        artifact = self.artifact()
        invalids = [{"guided_rank": 4, "target_modules": ["first"], "expected_calibration_identity": self.cal},
                    {"guided_rank": 1, "target_modules": ["missing"], "expected_calibration_identity": self.cal},
                    {"guided_rank": 1, "target_modules": ["first"], "expected_calibration_identity": None}]
        for values in invalids:
            with self.assertRaises(GuidedInitializationError):
                validate_guided_artifact(artifact, **values)
        for update in ({"sample_ids": [7]}, {"seed": 3408}, {"calibration_max_seq_length": 128},
                       {"train_pool_sample_ids": [9, 7, 11]}, {"forbidden_dev_ids": [7]},
                       {"content_sha256": sha("other")}, {"ordered_id_sha256": sha("other")}):
            expected = dict(self.cal, **update)
            with self.subTest(update=update), self.assertRaises(GuidedInitializationError):
                validate_guided_artifact(artifact, guided_rank=1, target_modules=["first"], expected_calibration_identity=expected)
        with self.assertRaisesRegex(GuidedInitializationError, "artifact_base_identity_mismatch"):
            validate_guided_artifact(artifact, guided_rank=1, target_modules=["first"],
                expected_calibration_identity=self.cal, expected_base_identity={"name_or_path": "different"})

    def test_invalid_artifact_later_dimensions_or_nonfinite_leave_all_model_state_unchanged(self):
        artifact = self.artifact()
        pairs = copy.deepcopy(artifact["factors"])
        a, b, _ = balance_lora_factors_per_rank_l2(torch.randn(3, 3), torch.randn(4, 3))
        pairs["second"] = {"A": a, "B": b}
        wrong = initialization._new_artifact(pairs, artifact["metadata"])
        for bad in (wrong, copy.deepcopy(artifact)):
            if bad is not wrong:
                bad["factors"]["second"]["A"][0, 0] = float("nan")
            wrapped = model(rank=4, alpha=8).train()
            snapshot = self.snapshot(wrapped)
            with self.assertRaises(GuidedInitializationError):
                self.initialize(wrapped, bad, 2)
            self.assert_unchanged(wrapped, snapshot)
            self.assertFalse(getattr(wrapped, "_guided_random_lora_initialized", False))

    def test_reserved_workspace_allocation_failure_is_before_any_model_mutation(self):
        artifact = self.artifact()
        wrapped = model(rank=4, alpha=8).train()
        wrapped.base_model.model.first.eval()
        snapshot = self.snapshot(wrapped)
        with mock.patch("efficient_llm.training.initialization.torch.empty", side_effect=RuntimeError("workspace denied")):
            with self.assertRaisesRegex(RuntimeError, "workspace denied"):
                self.initialize(wrapped, artifact, 2)
        self.assert_unchanged(wrapped, snapshot)
        self.assertFalse(getattr(wrapped, "_guided_random_lora_initialized", False))

    def test_existing_grad_nonpristine_B_and_bad_scaling_fail_before_changes(self):
        artifact = self.artifact()
        for mutation in ("grad", "B", "scaling"):
            wrapped = model(rank=3, alpha=3)
            layer = wrapped.base_model.model.second
            with torch.no_grad():
                if mutation == "grad":
                    layer.lora_A["default"].weight.grad = torch.ones_like(layer.lora_A["default"].weight)
                elif mutation == "B":
                    layer.lora_B["default"].weight[0, 0] = 1
                else:
                    layer.scaling["default"] = 0.
            snapshot = self.snapshot(wrapped)
            with self.subTest(mutation=mutation), self.assertRaises(GuidedInitializationError):
                self.initialize(wrapped, artifact, 2)
            self.assert_unchanged(wrapped, snapshot)

    def test_artifact_overwrite_corruption_receipt_and_path_confinement_fail_closed(self):
        artifact = self.artifact()
        with self.assertRaises(FileExistsError):
            self.artifact()
        with self.assertRaises(GuidedInitializationError):
            import_guided_artifact(self.source, initialization.PROJECT_ROOT / "forbidden-guided-output", expected_calibration_identity=self.cal)
        receipt = self.root / "source-verified.json"
        value = json.loads(receipt.read_text())
        value["passed"] = False
        receipt.write_text(json.dumps(value))
        with self.assertRaisesRegex(GuidedInitializationError, "not_independently_verified"):
            self.artifact(label="unverified")
        self.assertFalse((self.root / "unverified").exists())
        factor_file = self.root / "artifact" / "guided_factors.safetensors"
        data = factor_file.read_bytes()
        factor_file.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaisesRegex(GuidedInitializationError, "artifact_factor_file_hash_mismatch"):
            load_guided_artifact(self.root / "artifact")

    def test_missing_historical_dataset_fingerprint_is_not_invented(self):
        artifact = self.artifact()
        wrapped = model()
        wanted = dict(self.cal, fingerprint="current-split-fingerprint")
        report = initialize_guided_random_lora(wrapped, artifact, 1, expected_calibration_identity=wanted,
                                              expected_base_identity=self.base)
        self.assertFalse(report["calibration_compatibility"]["dataset_fingerprint_checked"])
        self.assertIn("not recorded", report["calibration_compatibility"]["historical_fingerprint_note"])
        self.assertEqual(report["calibration_compatibility"]["calibration_max_seq_length"], 384)

    def test_legacy_artifact_sampling_seed_reuse_keeps_metadata_and_identity_unchanged(self):
        fresh = self.artifact(label="new-format-seed-fixture")
        legacy = self.root / "legacy-seed-fixture"
        legacy.mkdir()
        metadata = copy.deepcopy(fresh["metadata"])
        metadata.pop("sampling_seed")
        (legacy / initialization.FACTOR_FILE).write_bytes(
            (self.root / "new-format-seed-fixture" / initialization.FACTOR_FILE).read_bytes())
        (legacy / initialization.MARKER_FILE).write_text(
            json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        before = {path.name: path.read_bytes() for path in legacy.iterdir()}
        old_identity = {"path": str(legacy.resolve()),
                        "metadata_sha256": initialization._file_record(legacy / initialization.MARKER_FILE)["sha256"],
                        "factors_sha256": initialization._file_record(legacy / initialization.FACTOR_FILE)["sha256"],
                        "capacity_rank": metadata["capacity_rank"], "base_identity": metadata["base_identity"],
                        "calibration_identity": metadata["calibration_identity"]}
        old_identity["artifact_sha256"] = initialization._digest(old_identity)
        for training_seed in (11, 29):
            expected = dict(self.cal, sampling_seed=3407, seed=training_seed, training_seed=training_seed)
            loaded = validate_guided_artifact(legacy, target_modules=["first"], guided_rank=1,
                                              expected_calibration_identity=expected)
            self.assertEqual(loaded["identity"], old_identity)
            self.assertNotIn("sampling_seed", loaded["metadata"])
            self.assertNotIn("sampling_seed", loaded["identity"])
            self.assertNotIn("seed", loaded["identity"])
            check = initialization._calibration_check(loaded["metadata"], expected)
            self.assertEqual(check["sampling_seed"], 3407)
            self.assertEqual(check["seed"], 3407)
        nested = {"calibration_identity": {key: self.cal[key] for key in
                  ("sample_ids", "content_sha256", "ordered_id_sha256")},
                  "sampling_seed": 3407, "seed": 99, "training_seed": 99,
                  "calibration_max_seq_length": 384}
        self.assertEqual(validate_guided_artifact(legacy, target_modules=["first"], guided_rank=1,
            expected_calibration_identity=nested)["identity"], old_identity)
        with self.assertRaisesRegex(GuidedInitializationError, "sampling_seed_mismatch"):
            validate_guided_artifact(legacy, target_modules=["first"], guided_rank=1,
                expected_calibration_identity=dict(self.cal, sampling_seed=3408, seed=11))
        self.assertEqual(before, {path.name: path.read_bytes() for path in legacy.iterdir()})
        self.assertEqual(load_guided_artifact(legacy)["identity"], old_identity)

    def test_new_import_records_sampling_seed_not_source_training_seed(self):
        source, _, _ = self.source_checkpoint(label="separate-seeds", training_seed=123, sampling_seed=3407)
        expected = dict(self.cal, sampling_seed=3407, seed=999, training_seed=999)
        artifact = import_guided_artifact(source, self.root / "separate-seed-import",
            expected_calibration_identity=expected, verification_path=self.root / "separate-seeds-verified.json",
            base_identity=self.base)
        self.assertEqual(artifact["metadata"]["sampling_seed"], 3407)
        self.assertEqual(artifact["metadata"]["seed"], 3407)
        self.assertEqual(artifact["identity"]["sampling_seed"], 3407)
        self.assertEqual(artifact["identity"]["seed"], 3407)
        inconsistent = copy.deepcopy(artifact)
        inconsistent["metadata"]["seed"] = 999
        with self.assertRaisesRegex(GuidedInitializationError, "sampling_seed_alias_mismatch"):
            validate_guided_artifact(inconsistent, target_modules=["first"], guided_rank=1,
                                     expected_calibration_identity=expected)

    def test_prepare_records_sampling_seed_and_configurable_dropout_with_mocked_calibration(self):
        base = TinyBase()
        batches = [{"input_ids": torch.ones(1, 4, dtype=torch.long)} for _ in range(2)]
        artifacts = []
        for index, dropout in enumerate((.1, .3)):
            expected = dict(self.cal, sampling_seed=3407, seed=123 + index, training_seed=123 + index)
            def fake_calibration(wrapped, values, **kwargs):
                self.assertEqual(len(list(values)), 2)
                self.assertEqual(wrapped.peft_config["default"].lora_dropout, dropout)
                for name in kwargs["target_modules"]:
                    layer = dict(wrapped.named_modules())[name]
                    self.assertEqual(layer.lora_dropout["default"].p, dropout)
                    with torch.no_grad():
                        layer.lora_B["default"].weight.fill_(.25)
                return {"algorithm": "mocked-only", "modules": {
                    name: {"calibration_batches": 2} for name in kwargs["target_modules"]}}
            with mock.patch("efficient_llm.training.initialization.initialize_tara", side_effect=fake_calibration):
                artifacts.append(prepare_guided_artifact(copy.deepcopy(base), None, batches, 2,
                    ["first", "second"], self.root / f"dropout-{index}", base_identity=self.base,
                    calibration_identity=expected, seed=3407, calibration_max_seq_length=384,
                    lora_dropout=dropout))
            artifact = artifacts[-1]
            self.assertEqual(artifact["metadata"]["lora_dropout"], dropout)
            self.assertEqual(artifact["metadata"]["sampling_seed"], 3407)
            self.assertEqual(artifact["metadata"]["seed"], 3407)
            self.assertEqual(artifact["metadata"]["calibration_identity"]["seed"], 3407)
            self.assertNotIn("training_seed", artifact["metadata"]["calibration_identity"])
        self.assertEqual(artifacts[0]["identity"]["factors_sha256"], artifacts[1]["identity"]["factors_sha256"])
        self.assertNotEqual(artifacts[0]["identity"]["metadata_sha256"], artifacts[1]["identity"]["metadata_sha256"])
        for index, invalid in enumerate((-1., 1., float("nan"), float("inf"), True)):
            with mock.patch("efficient_llm.training.initialization.initialize_tara") as calibration:
                with self.assertRaisesRegex(GuidedInitializationError, "lora_dropout"):
                    prepare_guided_artifact(TinyBase(), None, batches, 2, ["first"], self.root / f"bad-dropout-{index}",
                        base_identity=self.base, calibration_identity=self.cal, seed=3407,
                        calibration_max_seq_length=384, lora_dropout=invalid)
                calibration.assert_not_called()

    def test_nested_sampling_identity_prefix_and_dev_anchors_are_checked(self):
        artifact = self.artifact()
        expected = {"calibration_identity": {key: self.cal[key] for key in
                    ("sample_ids", "content_sha256", "ordered_id_sha256")},
                    "seed": 3407, "calibration_max_seq_length": 384,
                    "train_pool_sample_ids": [7, 9, 11], "dev_pool_sample_ids": [8, 10]}
        validate_guided_artifact(artifact, target_modules=["first"], guided_rank=1,
                                 expected_calibration_identity=expected)
        expected["dev_pool_sample_ids"].append(7)
        with self.assertRaisesRegex(GuidedInitializationError, "overlaps_forbidden_dev"):
            validate_guided_artifact(artifact, target_modules=["first"], guided_rank=1,
                                     expected_calibration_identity=expected)

    def test_prepare_declared_count_length_capacity_fail_without_real_calibration(self):
        cases = [(2, ["first"], [{"input_ids": torch.ones(1, 4, dtype=torch.long)}]),
                 (0, ["first"], [{}, {}]),
                 (5, ["first"], [{}, {}]),
                 (2, ["missing"], [{}, {}])]
        for index, (capacity, targets, batches) in enumerate(cases):
            with mock.patch("efficient_llm.training.initialization.initialize_tara") as calibration:
                with self.assertRaises(GuidedInitializationError):
                    prepare_guided_artifact(TinyBase(), None, batches, capacity, targets,
                        self.root / f"invalid-prepare-{index}", base_identity=self.base,
                        calibration_identity=self.cal, seed=3407, calibration_max_seq_length=384)
                calibration.assert_not_called()
            self.assertFalse((self.root / f"invalid-prepare-{index}").exists())
        def only_iterate(wrapped, batches, **kwargs):
            list(batches)  # Validate token cap WITHOUT a forward/backward pass.
            raise AssertionError("overlong batches should fail first")
        with mock.patch("efficient_llm.training.initialization.initialize_tara", side_effect=only_iterate):
            with self.assertRaisesRegex(GuidedInitializationError, "exceed_declared_calibration_length"):
                prepare_guided_artifact(TinyBase(), None,
                    [{"input_ids": torch.ones(1, 385, dtype=torch.long)} for _ in range(2)],
                    2, ["first"], self.root / "overlong", base_identity=self.base,
                    calibration_identity=self.cal, seed=3407, calibration_max_seq_length=384)
        self.assertFalse((self.root / "overlong").exists())

    def test_explicit_prepare_future_API_only_calls_mocked_calibration_and_preserves_rng(self):
        fresh = TinyBase()
        rng = initialization._rng()
        batches = [{"input_ids": torch.tensor([[1, 2, 3, 4]])} for _ in range(2)]
        def fake_calibration(wrapped, batches, **kwargs):
            self.assertEqual(len(list(batches)), 2)
            names = kwargs["target_modules"]
            self.assertEqual(len(kwargs["target_groups"]), 2)
            for name in names:
                module = dict(wrapped.named_modules())[name]
                self.assertEqual(module.scaling["default"], 1.)
                self.assertEqual(module.lora_A["default"].weight.shape[0], 2)
                with torch.no_grad():
                    module.lora_B["default"].weight.fill_(.25)
            return {"algorithm": "mocked-only", "c": .01, "calibration_passes": 2,
                    "modules": {name: {"calibration_batches": 2} for name in names}}
        with (mock.patch.object(fresh, "forward", side_effect=AssertionError("No actual calibration/forward")),
              mock.patch("efficient_llm.training.initialization.initialize_tara", side_effect=fake_calibration) as calibration):
            artifact = prepare_guided_artifact(fresh, None, batches, 2, ["first", "second"], self.root / "prepared",
                base_identity=self.base, calibration_identity=self.cal, seed=3407, calibration_max_seq_length=384)
        calibration.assert_called_once()
        self.assert_rng(rng)
        self.assertEqual(artifact["metadata"]["capacity_rank"], 2)
        self.assertEqual(artifact["metadata"]["lora_dropout"], .05)
        self.assertEqual(artifact["metadata"]["sampling_seed"], artifact["metadata"]["seed"])
        self.assertEqual(artifact["metadata"]["source"]["kind"], "explicit fresh Algorithm 1 preparation")
        # An output conflict fails before even constructing another PEFT/calibration.
        with mock.patch("efficient_llm.training.initialization.initialize_tara") as calibration, self.assertRaises(FileExistsError):
            prepare_guided_artifact(TinyBase(), None, batches, 2, ["first"], self.root / "prepared",
                base_identity=self.base, calibration_identity=self.cal, seed=3407, calibration_max_seq_length=384)
        calibration.assert_not_called()

if __name__ == "__main__":
    unittest.main()
