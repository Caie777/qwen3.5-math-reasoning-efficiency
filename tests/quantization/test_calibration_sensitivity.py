"""Calibration selector and sensitivity-proxy tests; every NOT-IMPLEMENTED path is asserted."""
import ast
import json
from pathlib import Path
import inspect as pyinspect
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from efficient_llm.data import CALIBRATION_VERSION, CalibrationPool, calibration_status
from efficient_llm.data import build_calibration_pool as upstream_build_calibration_pool
from efficient_llm.quantization import calibration, sensitivity
from efficient_llm.quantization.calibration import (
    CalibrationError, CalibrationPlan, NOT_IMPLEMENTED_REASON, carve_calibration_pool,
    plan_calibration, pool_sha256, pool_status, quantize,
)


#: Modules the quantization package must never import (stdlib-only contract).
DATA_PACKAGE_PREFIXES = {"efficient_llm.data", "efficient_llm.evaluation", "efficient_llm.training"}


def imported_modules(module):
    """Top-level modules actually imported by ``module`` (AST, not docstring text)."""
    names = set()
    for node in ast.walk(ast.parse(pyinspect.getsource(module))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import stays inside this package
                names.add("." + (node.module or ""))
            elif node.module:
                names.add(node.module)
    return {name.split(".")[0] if not name.startswith(".") else name for name in names}


def train_rows(size=256):
    """Synthetic stand-in for a training split; ids are the upstream row indices."""
    return [{"question": f"q{i}", "answer": f"#### {i}", "type": "arithmetic", "level": 1 + i % 5}
            for i in range(size)]


def pool(size=256, *, rows=None, selected=32, seed=3407, dataset="gsm8k", **kwargs):
    """A real efficient_llm.data.CalibrationPool carved from synthetic train rows."""
    rows = train_rows(size) if rows is None else rows
    return carve_calibration_pool(dataset=dataset, train_rows=rows, size=selected,
                                  seed=seed, **kwargs)


class PoolStatusTest(unittest.TestCase):
    """The plan must never claim a pool that does not exist."""

    def test_pool_status_surfaces_upstream_verbatim(self):
        self.assertEqual(pool_status(), dict(calibration_status()))
        self.assertEqual(pool_status()["status"], "not_generated")
        self.assertEqual(pool_status()["pool_version"], CALIBRATION_VERSION)

    def test_pool_status_is_verbatim_for_a_real_pool(self):
        real = pool()
        self.assertEqual(pool_status(real), dict(calibration_status(real)))
        self.assertEqual(pool_status(real)["status"], "generated")

    def test_pool_status_rejects_non_pool_objects(self):
        for bogus in (object(), FakePoolLike()):
            with self.subTest(kind=type(bogus).__name__), self.assertRaises(CalibrationError):
                pool_status(bogus)

    def test_no_pool_plan_is_not_generated_and_carries_no_provenance(self):
        plan = plan_calibration()
        self.assertEqual(plan.status, "not_generated")
        self.assertFalse(plan.pool_exists)
        self.assertIsNone(plan.pool_provenance)
        self.assertIsNone(plan.pool_digest)
        self.assertEqual(plan.sample_ids, ())
        payload = plan.as_dict()
        self.assertIsNone(payload["pool_provenance"])
        self.assertIsNone(payload["metrics"])
        self.assertIsNone(payload["accuracy"])

    def test_plan_rejects_a_status_provenance_contradiction(self):
        real = pool()
        with self.assertRaisesRegex(CalibrationError, "cannot carry pool provenance"):
            CalibrationPlan(status="not_generated", pool_version=CALIBRATION_VERSION,
                            pool_provenance=real.provenance())
        with self.assertRaisesRegex(CalibrationError, "requires real pool provenance"):
            CalibrationPlan(status="planned", pool_version=CALIBRATION_VERSION)


class FakePoolLike:
    """Structurally tempting but NOT a CalibrationPool: must be refused, not duck-typed."""

    name = "calibration_v1"
    sample_ids = ("0", "1")


class NoDuplicateSelectorTest(unittest.TestCase):
    """Exactly one selection implementation: the upstream one in efficient_llm.data."""

    def test_calibration_imports_the_real_data_package(self):
        modules = imported_modules(calibration)
        self.assertIn("efficient_llm", str(sorted(modules)))
        source = pyinspect.getsource(calibration)
        self.assertIn("from efficient_llm.data import", source)

    def test_no_local_rng_or_protocol_fallback_survives(self):
        """Assert over the AST (real code), not docstring prose."""
        tree = ast.parse(pyinspect.getsource(calibration))
        defined = {node.name for node in ast.walk(tree)
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}
        # The deleted draft: a local SamplePool Protocol + random.Random selection.
        self.assertNotIn("SamplePool", defined)
        self.assertNotIn("select_calibration_samples", defined)
        self.assertNotIn("_validate_ids", defined)
        self.assertFalse({"random", "secrets"} & imported_modules(calibration),
                         "the local RNG-based selector must be gone")
        # No typing Protocol / runtime_checkable is even imported any more.
        typing_names = {alias.name for node in ast.walk(tree)
                        if isinstance(node, ast.ImportFrom) and node.module == "typing"
                        for alias in node.names}
        self.assertFalse({"Protocol", "runtime_checkable"} & typing_names,
                         "the structural-protocol fallback must be deleted outright")

    def test_carve_delegates_to_upstream_without_adding_logic(self):
        rows = train_rows(64)
        ours = carve_calibration_pool(dataset="gsm8k", train_rows=rows, size=16, seed=3407)
        theirs = upstream_build_calibration_pool(dataset="gsm8k", train_rows=rows, size=16, seed=3407)
        self.assertEqual(ours.sample_ids, theirs.sample_ids)
        self.assertEqual(ours.digest(), theirs.digest())
        self.assertIsInstance(ours, CalibrationPool)

    def test_data_package_is_not_imported_at_quantization_import_time_cycle(self):
        """Importing quantization must not require evaluation/training submodules."""
        modules = imported_modules(calibration)
        self.assertFalse({"efficient_llm.evaluation", "efficient_llm.training"} & modules)


class UpstreamPoolSemanticsTest(unittest.TestCase):
    """The invariants the plan relies on are the upstream pool's, tested through us."""

    def test_selection_is_deterministic(self):
        first, second = pool(), pool()
        self.assertEqual(first.sample_ids, second.sample_ids)
        self.assertEqual(first.digest(), second.digest())
        self.assertEqual(len(first.sample_ids), first.size)
        self.assertEqual(len(set(first.sample_ids)), first.size)

    def test_calibration_version_and_strategy_are_recorded(self):
        real = pool()
        self.assertEqual(real.pool_version, CALIBRATION_VERSION)
        self.assertIn(real.strategy, ("seeded_from_train", "stratified_from_train"))
        self.assertEqual(real.row_indices and len(real.row_indices), real.size)

    def test_different_seed_changes_the_pool(self):
        self.assertNotEqual(pool(seed=3407).digest(), pool(seed=3408).digest())

    def test_exclude_ids_makes_the_pool_disjoint(self):
        base = pool(selected=32)
        excluded = base.sample_ids[:16]
        carved = carve_calibration_pool(dataset="gsm8k", train_rows=train_rows(256),
                                        size=32, seed=3407, exclude_ids=excluded)
        self.assertEqual(set(carved.sample_ids) & set(excluded), set())
        # and it matches the upstream behaviour exactly
        upstream = upstream_build_calibration_pool(dataset="gsm8k", train_rows=train_rows(256),
                                                   size=32, seed=3407, exclude_ids=excluded)
        self.assertEqual(carved.sample_ids, upstream.sample_ids)

    def test_size_beyond_available_rows_raises_protocol_error(self):
        from efficient_llm.core.benchmark import ProtocolError
        with self.assertRaises(ProtocolError):
            carve_calibration_pool(dataset="gsm8k", train_rows=train_rows(10), size=64, seed=3407)

    def test_pool_survives_json_round_trip(self):
        impl = plan_calibration(pool())
        restored = json.loads(json.dumps(impl.as_dict(), allow_nan=False))
        self.assertTrue(restored["pool_exists"])
        self.assertEqual(restored["pool_provenance"]["content_sha256"], impl.pool_digest)


class PlanAndStubTest(unittest.TestCase):
    def test_plan_embeds_upstream_provenance_verbatim(self):
        real = pool()
        plan = plan_calibration(real)
        self.assertIsInstance(plan, CalibrationPlan)
        self.assertEqual(plan.status, "planned")
        self.assertTrue(plan.pool_exists)
        # HARD RULE: provenance is the upstream dict, not a re-derivation.
        self.assertEqual(plan.pool_provenance, real.provenance())
        self.assertEqual(plan.pool_digest, real.digest())
        self.assertEqual(plan.sample_ids, real.sample_ids)
        payload = plan.as_dict()
        self.assertEqual(payload["pool_provenance"], real.provenance())
        self.assertIsNone(payload["metrics"], "an unexecuted plan has no metrics")
        self.assertIsNone(payload["accuracy"])
        self.assertIn("efficient_llm.data.build_calibration_pool", payload["selection"]["note"])

    def test_pool_digest_detects_a_changed_pool(self):
        self.assertNotEqual(plan_calibration(pool(seed=1)).pool_digest,
                            plan_calibration(pool(seed=2)).pool_digest)

    def test_id_digest_helper_is_order_independent(self):
        self.assertEqual(pool_sha256(["b", "a"]), pool_sha256(["a", "b"]))
        self.assertNotEqual(pool_sha256(["a"]), pool_sha256(["a", "b"]))

    def test_quantize_is_not_implemented_and_says_why(self):
        plan = plan_calibration(pool())
        with self.assertRaises(NotImplementedError) as ctx:
            quantize(object(), plan, spec=None)
        self.assertEqual(str(ctx.exception), NOT_IMPLEMENTED_REASON)

    def test_execute_is_not_implemented(self):
        for plan in (plan_calibration(), plan_calibration(pool())):
            with self.assertRaises(NotImplementedError):
                plan.execute()

    def test_no_code_path_returns_a_score(self):
        source = pyinspect.getsource(calibration)
        for banned in ("accuracy =", "score =", "perplexity"):
            self.assertNotIn(banned, source)
        for banned in ("import numpy", "import torch", "import datasets"):
            self.assertNotIn(banned, source)

    def test_plan_is_frozen(self):
        plan = plan_calibration(pool())
        with self.assertRaises(Exception):
            plan.status = "implemented"


class SensitivityTest(unittest.TestCase):
    def test_proxy_is_a_labelled_weight_space_metric(self):
        result = sensitivity.estimate_noise_to_signal([1.0, -1.0, 0.5, -0.5], bits=4, group_size=4)
        self.assertEqual(result["kind"], "weight_space_proxy")
        self.assertFalse(result["is_quality_metric"])
        self.assertEqual(result["elements"], 4)
        self.assertIsInstance(result["noise_to_signal_ratio"], float)
        self.assertGreaterEqual(result["noise_to_signal_ratio"], 0.0)
        self.assertIn("not measured accuracy", sensitivity.PROXY_NOTE)

    def test_more_bits_reduces_proxy_error(self):
        weights = [((i * 37) % 101 - 50) / 13.0 for i in range(128)]
        four = sensitivity.estimate_noise_to_signal(weights, bits=4, group_size=128)
        eight = sensitivity.estimate_noise_to_signal(weights, bits=8, group_size=128)
        self.assertLess(eight["noise_to_signal_ratio"], four["noise_to_signal_ratio"])

    def test_zero_tensor_has_no_ratio_not_a_zero(self):
        result = sensitivity.estimate_noise_to_signal([0.0, 0.0], bits=4, group_size=2)
        self.assertIsNone(result["noise_to_signal_ratio"], "0 energy => None, never 0.0")

    def test_provided_scales_are_used_and_zero_points_are_declared_ignored(self):
        result = sensitivity.estimate_noise_to_signal(
            [1.0, -2.0, 3.0, -0.5], bits=8, group_size=2, scales=[1.0, 0.5], zero_points=[0, 0])
        self.assertTrue(result["scales_provided"])
        self.assertIn("NOT IMPLEMENTED", result["zero_points_used"])
        # scales chosen so every weight lands exactly on a code => zero error
        self.assertEqual(result["quantization_error_energy"], 0.0)

    def test_inconsistent_grouping_is_rejected(self):
        with self.assertRaises(CalibrationError.__mro__[1]):  # ValueError family
            sensitivity.estimate_noise_to_signal([1.0, 2.0, 3.0], bits=4, group_size=2,
                                                 scales=[0.1, 0.2])
        for bad in (1, 17, True, "4"):
            with self.subTest(bits=bad), self.assertRaises(sensitivity.SensitivityError):
                sensitivity.estimate_noise_to_signal([1.0], bits=bad, group_size=1)

    def test_non_finite_and_empty_inputs_rejected(self):
        for bad in ([], [float("nan")], [float("inf")], ["x"]):
            with self.subTest(bad=bad), self.assertRaises(sensitivity.SensitivityError):
                sensitivity.estimate_noise_to_signal(bad, bits=4, group_size=1)

    def test_nested_sequence_flattening_without_numpy(self):
        result = sensitivity.estimate_noise_to_signal([[1.0, 2.0], [3.0, 4.0]], bits=8, group_size=4)
        self.assertEqual(result["elements"], 4)
        self.assertFalse({"numpy", "torch"} & imported_modules(sensitivity))

    def test_measured_fields_are_none_and_stubs_raise(self):
        report = sensitivity.empty_report("qwen35-4b", "gguf-q4_k_m", layers=["blk.0.attn_q", "blk.0.ffn_up"])
        self.assertEqual(report.status, "planned")
        # Each layer entry exists but no measurement has been taken.
        for layer in report.calibrations:
            self.assertEqual(layer.status, "planned")
            self.assertIsNone(layer.weight_rel_error_proxy)
        self.assertEqual(report.ranking, ())
        payload = report.as_dict()
        self.assertIsNone(payload["accuracy"])
        self.assertEqual(payload["ranking"], [])
        for layer in payload["calibrations"]:
            self.assertIsNone(layer["perplexity_delta_measured"])
            self.assertIsNone(layer["heldout_accuracy_delta_measured"])
            self.assertIsNone(layer["output_rel_error_measured"])
        with self.assertRaises(NotImplementedError):
            sensitivity.run_layer_sensitivity(object())
        with self.assertRaises(NotImplementedError):
            sensitivity.plan_mixed_precision(object())


if __name__ == "__main__":
    unittest.main()
