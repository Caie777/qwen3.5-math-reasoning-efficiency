"""Local mathematical/PEFT-layer toys only; no model loading or experiments."""
import copy
import json
import math
import random
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.factor_balance import FactorBalanceError, balance_lora_factors_per_rank_l2, balance_model_lora_factors_per_rank_l2  # noqa: E402

class TestPerRankL2Balance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.a = torch.randn(3, 5) * torch.tensor([1e-4, 3., .02])[:, None]
        self.b = torch.randn(4, 3) * torch.tensor([1e4, .3, 20.])[None, :]

    def test_rank_one_uses_ordinary_l2_not_squared_norm_or_global_scaling(self):
        a = torch.tensor([[3., 4.]], dtype=torch.float64)
        b = torch.tensor([[0.], [12.]], dtype=torch.float64)
        new_a, new_b, report = balance_lora_factors_per_rank_l2(a, b)
        c = math.sqrt(12. / 5.)
        torch.testing.assert_close(new_a, c * a)
        torch.testing.assert_close(new_b, b / c)
        self.assertAlmostEqual(report["per_rank"][0]["c"], c)
        self.assertAlmostEqual(report["per_rank"][0]["a_norm_after"], math.sqrt(60.))
        self.assertAlmostEqual(report["per_rank"][0]["b_norm_after"], math.sqrt(60.))
        torch.testing.assert_close(new_b @ new_a, b @ a)

    def test_every_rank_and_layer_preserved_with_nonunit_peft_scaling(self):
        new_a, new_b, report = balance_lora_factors_per_rank_l2(self.a, self.b, scaling=7.25)
        for index in range(3):
            torch.testing.assert_close(torch.outer(new_b[:, index], new_a[index]),
                                       torch.outer(self.b[:, index], self.a[index]), rtol=4e-6, atol=1e-6)
            rank = report["per_rank"][index]
            self.assertAlmostEqual(rank["norm_ratio_after"], 1., places=6)
            self.assertAlmostEqual(rank["c"], math.sqrt(rank["b_norm_before"] / rank["a_norm_before"]))
            self.assertLess(rank["outer_product_invariance"]["relative_error"], 2e-6)
        torch.testing.assert_close(7.25 * (new_b @ new_a), 7.25 * (self.b @ self.a), rtol=4e-6, atol=2e-5)
        self.assertLess(report["layer"]["ba_invariance"]["relative_error"], 2e-6)
        self.assertAlmostEqual(report["layer"]["factor_b_over_a_before"],
                               float(torch.linalg.vector_norm(self.b.double()) /
                                     torch.linalg.vector_norm(self.a.double())), places=5)
        self.assertAlmostEqual(report["layer"]["factor_b_over_a_after"], 1., places=6)
        self.assertAlmostEqual(report["layer"]["effective_ba_norm_before"],
                               7.25 * float(torch.linalg.vector_norm((self.b @ self.a).double())), places=5)
        self.assertTrue(report["not_original_tara_algorithm"])
        json.dumps(report, allow_nan=False)

    def test_simple_linear_output_and_bias_unchanged(self):
        base = nn.Linear(5, 4)
        inputs = torch.randn(2, 7, 5)
        new_a, new_b, _ = balance_lora_factors_per_rank_l2(self.a, self.b, scaling=.37)
        before = base(inputs) + .37 * torch.nn.functional.linear(torch.nn.functional.linear(inputs, self.a), self.b)
        after = base(inputs) + .37 * torch.nn.functional.linear(torch.nn.functional.linear(inputs, new_a), new_b)
        torch.testing.assert_close(after, before, rtol=2e-6, atol=2e-6)

    def test_inputs_flags_gradients_dtype_and_storage_preserved(self):
        for dtype in (torch.float32, torch.float64):
            a = self.a.to(dtype).detach().requires_grad_(True)
            b = self.b.to(dtype).detach()
            a.grad = torch.ones_like(a)
            b.grad = torch.full_like(b, 2.)
            gradient_a, gradient_b = a.grad, b.grad
            old_a, old_b = a.detach().clone(), b.detach().clone()
            new_a, new_b, _ = balance_lora_factors_per_rank_l2(a, b)
            torch.testing.assert_close(a, old_a, rtol=0, atol=0)
            torch.testing.assert_close(b, old_b, rtol=0, atol=0)
            self.assertIs(a.grad, gradient_a)
            self.assertIs(b.grad, gradient_b)
            self.assertTrue(a.requires_grad)
            self.assertFalse(b.requires_grad)
            self.assertEqual(new_a.requires_grad, a.requires_grad)
            self.assertEqual(new_b.requires_grad, b.requires_grad)
            self.assertTrue(new_a.is_leaf and new_b.is_leaf)
            self.assertIsNone(new_a.grad_fn)
            self.assertIsNone(new_b.grad_fn)
            self.assertIsNone(new_a.grad)
            self.assertIsNone(new_b.grad)
            self.assertEqual(new_a.dtype, dtype)
            self.assertEqual(new_b.dtype, dtype)
            self.assertNotEqual(new_a.data_ptr(), a.data_ptr())
            self.assertNotEqual(new_b.data_ptr(), b.data_ptr())

    def test_float64_rescaling_handles_extreme_float32_imbalance_without_epsilon(self):
        a = torch.tensor([[1e-30, -2e-30, 3e-30]])
        b = torch.tensor([[1e30], [-2e30]])
        new_a, new_b, report = balance_lora_factors_per_rank_l2(a, b)
        self.assertGreater(report["per_rank"][0]["c"], 1e29)
        self.assertAlmostEqual(report["per_rank"][0]["norm_ratio_after"], 1., places=6)
        torch.testing.assert_close(new_b @ new_a, b @ a, rtol=3e-6, atol=1e-6)
        json.dumps(report, allow_nan=False)

    def test_float64_stable_norm_and_coefficient_avoid_squaring_and_ratio_overflow(self):
        a = torch.tensor([[1e-300, -2e-300]], dtype=torch.float64)
        b = torch.tensor([[1e300], [-2e300]], dtype=torch.float64)
        new_a, new_b, report = balance_lora_factors_per_rank_l2(a, b)
        self.assertEqual(report["per_rank"][0]["norm_ratio_before"], "inf")
        self.assertTrue(math.isfinite(report["per_rank"][0]["c"]))
        torch.testing.assert_close(new_b @ new_a, b @ a)
        self.assertAlmostEqual(report["per_rank"][0]["norm_ratio_after"], 1.)
        json.dumps(report, allow_nan=False)

    def test_zero_nan_inf_fail_with_rank_factor_reason_without_input_mutation(self):
        cases = [("A", 1, "zero"), ("B", 2, "zero"), ("A", 2, float("nan")),
                 ("B", 1, float("inf")), ("A", 0, -float("inf"))]
        for factor, index, invalid in cases:
            a, b = self.a.clone(), self.b.clone()
            target = a[index] if factor == "A" else b[:, index]
            if invalid == "zero":
                target.zero_()
            else:
                target[0] = invalid
            before_a, before_b = a.clone(), b.clone()
            with self.subTest(case=(factor, index, invalid)), self.assertRaises(FactorBalanceError) as caught:
                balance_lora_factors_per_rank_l2(a, b)
            self.assertEqual(caught.exception.rank_index, index)
            self.assertEqual(caught.exception.factor, factor)
            self.assertEqual(caught.exception.reason, "zero_l2_norm" if invalid == "zero" else "nonfinite_values")
            self.assertIn(f"rank_index={index}", str(caught.exception))
            torch.testing.assert_close(a, before_a, rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(b, before_b, rtol=0, atol=0, equal_nan=True)

    def test_shapes_dtypes_scaling_and_nonfinite_products_fail_closed(self):
        for a, b in ((torch.ones(2, 3), torch.ones(4, 1)), (torch.ones(0, 3), torch.ones(4, 0)),
                     (torch.ones(2, 3, dtype=torch.int64), torch.ones(4, 2)),
                     (torch.ones(2, 3), torch.ones(4, 2, dtype=torch.float64))):
            with self.assertRaises(FactorBalanceError):
                balance_lora_factors_per_rank_l2(a, b)
        for scaling in (0, -1, float("nan"), float("inf"), None):
            with self.assertRaises(FactorBalanceError):
                balance_lora_factors_per_rank_l2(self.a, self.b, scaling=scaling)
        with self.assertRaisesRegex(FactorBalanceError, "nonfinite_product_before"):
            balance_lora_factors_per_rank_l2(torch.full((1, 2), 1e30), torch.full((2, 1), 1e30))

    def test_no_svd_and_per_rank_dense_diagnostics_are_sequential(self):
        import efficient_llm.training.peft.factor_balance as balance_module  # noqa: E402
        with (mock.patch("torch.linalg.svd", side_effect=AssertionError("No SVD")),
              mock.patch("torch.linalg.svdvals", side_effect=AssertionError("No SVD")),
              mock.patch("efficient_llm.training.peft.factor_balance._product_diagnostics",
                         wraps=balance_module._product_diagnostics) as products):
            _, _, report = balance_lora_factors_per_rank_l2(self.a, self.b)
        self.assertEqual(products.call_count, 4)
        self.assertEqual([call.kwargs.get("rank_index") for call in products.call_args_list], [None, 0, 1, 2])
        json.dumps(report, allow_nan=False)

class TestModelPerRankL2Balance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def model(self):
        from peft.tuners.lora.layer import Linear as PeftLinear
        model = nn.Sequential(PeftLinear(nn.Linear(3, 4), "default", r=2, lora_alpha=3, lora_dropout=.7),
                              PeftLinear(nn.Linear(4, 3), "default", r=2, lora_alpha=7, lora_dropout=.7))
        with torch.no_grad():
            for layer in model:
                layer.lora_A["default"].weight.mul_(1e-4)
                layer.lora_B["default"].weight.normal_(0, 1e4)
        return model

    def assert_rng(self, state):
        torch.testing.assert_close(torch.get_rng_state(), state[0], rtol=0, atol=0)
        self.assertEqual(random.getstate(), state[1])
        current = np.random.get_state()
        self.assertEqual(current[0], state[2][0])
        np.testing.assert_array_equal(current[1], state[2][1])
        self.assertEqual(current[2:], state[2][2:])

    def test_tiny_peft_wrapper_preserves_outputs_base_bias_flags_rng_and_reports(self):
        model = self.model().train()
        model[0].eval()
        model[1].lora_A["default"].weight.requires_grad_(False)
        flags = {module: module.training for module in model.modules()}
        requires = [p.requires_grad for p in model.parameters()]
        originals = {name: p.detach().clone() for name, p in model.named_parameters()}
        rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
        report = balance_model_lora_factors_per_rank_l2(model)
        self.assert_rng(rng)
        self.assertEqual(flags, {module: module.training for module in model.modules()})
        self.assertEqual(requires, [p.requires_grad for p in model.parameters()])
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(report["module_count"], 2)
        self.assertEqual(report["rank_components"], 4)
        self.assertEqual(report["target_modules"], ["0", "1"])
        self.assertTrue(model._tara_per_rank_l2_balance_applied)
        self.assertAlmostEqual(report["summary"]["per_rank"]["norm_ratio_after"]["median"], 1., places=6)
        self.assertAlmostEqual(report["summary"]["per_layer"]["factor_b_over_a_after"]["median"], 1., places=6)
        before_ratios = [report["modules"][name]["layer"]["factor_b_over_a_before"] for name in ("0", "1")]
        self.assertAlmostEqual(report["summary"]["per_layer"]["factor_b_over_a_before"]["median"],
                               sum(before_ratios) / 2)
        self.assertLess(report["summary"]["max_ba_relative_error"], 1e-6)
        for name, parameter in model.named_parameters():
            if ".lora_A." not in name and ".lora_B." not in name:
                torch.testing.assert_close(parameter, originals[name], rtol=0, atol=0)
        inputs = torch.randn(2, 3)
        expected = inputs
        for index in range(2):
            prefix = str(index)
            expected = torch.nn.functional.linear(expected, originals[prefix + ".base_layer.weight"],
                                                   originals[prefix + ".base_layer.bias"]) + model[index].scaling["default"] * (
                expected @ originals[prefix + ".lora_A.default.weight"].T @ originals[prefix + ".lora_B.default.weight"].T)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(inputs), expected, rtol=2e-6, atol=2e-6)
        json.dumps(report, allow_nan=False)

    def test_duplicate_call_rejected_without_additional_factor_changes(self):
        model = self.model()
        balance_model_lora_factors_per_rank_l2(model)
        state = copy.deepcopy(model.state_dict())
        with self.assertRaisesRegex(FactorBalanceError, "model_already_balanced"):
            balance_model_lora_factors_per_rank_l2(model)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)

    def test_later_zero_rank_leaves_all_targets_unmodified_and_restores_rng_flags(self):
        import efficient_llm.training.peft.factor_balance as balance_module  # noqa: E402
        model = self.model().train()
        model[0].eval()
        with torch.no_grad():
            model[1].lora_A["default"].weight[1].zero_()
        state = copy.deepcopy(model.state_dict())
        flags = {module: module.training for module in model.modules()}
        requires = [p.requires_grad for p in model.parameters()]
        rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
        original_balance = balance_module.balance_lora_factors_per_rank_l2
        def exercising_restore(*args, **kwargs):
            torch.rand(2)
            random.random()
            np.random.rand()
            model.eval()
            next(model.parameters()).requires_grad_(True)
            return original_balance(*args, **kwargs)
        with mock.patch("efficient_llm.training.peft.factor_balance.balance_lora_factors_per_rank_l2", side_effect=exercising_restore):
            with self.assertRaises(FactorBalanceError) as caught:
                balance_model_lora_factors_per_rank_l2(model)
        self.assertEqual(caught.exception.target_name, "1")
        self.assertEqual(caught.exception.rank_index, 1)
        self.assertFalse(getattr(model, "_tara_per_rank_l2_balance_applied", False))
        self.assertEqual(flags, {module: module.training for module in model.modules()})
        self.assertEqual(requires, [p.requires_grad for p in model.parameters()])
        self.assert_rng(rng)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, state[name], rtol=0, atol=0)

    def test_later_nonfinite_rank_never_partially_installs_earlier_layer(self):
        for invalid in (float("nan"), float("inf")):
            model = self.model()
            with torch.no_grad():
                model[1].lora_B["default"].weight[0, 1] = invalid
            state = copy.deepcopy(model.state_dict())
            with self.subTest(value=invalid), self.assertRaises(FactorBalanceError) as caught:
                balance_model_lora_factors_per_rank_l2(model)
            self.assertEqual(caught.exception.target_name, "1")
            self.assertEqual(caught.exception.rank_index, 1)
            self.assertEqual(caught.exception.reason, "nonfinite_values")
            self.assertFalse(getattr(model, "_tara_per_rank_l2_balance_applied", False))
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, state[name], rtol=0, atol=0, equal_nan=True)

    def test_preinstall_gate_rejects_bad_staged_reports_without_any_partial_copy(self):
        import efficient_llm.training.peft.factor_balance as balance_module  # noqa: E402
        cases = [("ratio", 1.01, 1, "post_balance_norm_ratio_out_of_tolerance"),
                 ("ratio", float("nan"), 1, "post_balance_norm_ratio_out_of_tolerance"),
                 ("reported_norm", 2., 1, "post_balance_norm_ratio_out_of_tolerance"),
                 ("actual_norm", 2., 1, "post_balance_norm_ratio_out_of_tolerance"),
                 ("component", 1.1e-5, 1, "component_invariance_out_of_tolerance"),
                 ("component", "inf", 1, "component_invariance_out_of_tolerance"),
                 ("component", float("nan"), 1, "component_invariance_out_of_tolerance"),
                 ("component_absolute", float("inf"), 1, "component_invariance_out_of_tolerance"),
                 ("layer", 1.1e-5, None, "layer_ba_invariance_out_of_tolerance"),
                 ("layer", "inf", None, "layer_ba_invariance_out_of_tolerance"),
                 ("layer", float("inf"), None, "layer_ba_invariance_out_of_tolerance"),
                 ("layer", float("nan"), None, "layer_ba_invariance_out_of_tolerance")]
        original_balance = balance_module.balance_lora_factors_per_rank_l2
        for kind, invalid, expected_index, reason in cases:
            model = self.model().train()
            model[0].eval()
            original = copy.deepcopy(model.state_dict())
            flags = {module: module.training for module in model.modules()}
            requires = [p.requires_grad for p in model.parameters()]
            rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
            calls = 0
            def corrupt_later_report(*args, **kwargs):
                nonlocal calls
                calls += 1
                new_a, new_b, report = original_balance(*args, **kwargs)
                if calls == 2:
                    rank = report["per_rank"][1]
                    if kind == "ratio":
                        rank["norm_ratio_after"] = invalid
                    elif kind == "reported_norm":
                        rank["b_norm_after"] *= invalid
                    elif kind == "actual_norm":
                        new_a[1].mul_(invalid)
                    elif kind == "component":
                        rank["outer_product_invariance"]["relative_error"] = invalid
                    elif kind == "component_absolute":
                        rank["outer_product_invariance"]["max_abs_error"] = invalid
                    else:
                        report["layer"]["ba_invariance"]["relative_error"] = invalid
                return new_a, new_b, report
            with (self.subTest(kind=kind, invalid=invalid),
                  mock.patch("efficient_llm.training.peft.factor_balance.balance_lora_factors_per_rank_l2",
                             side_effect=corrupt_later_report),
                  self.assertRaises(FactorBalanceError) as caught):
                balance_model_lora_factors_per_rank_l2(model)
            self.assertEqual(calls, 2)  # All layers staged before the validation gate.
            self.assertEqual(caught.exception.target_name, "1")
            self.assertEqual(caught.exception.rank_index, expected_index)
            self.assertEqual(caught.exception.reason, reason)
            self.assertFalse(getattr(model, "_tara_per_rank_l2_balance_applied", False))
            self.assertEqual(flags, {module: module.training for module in model.modules()})
            self.assertEqual(requires, [p.requires_grad for p in model.parameters()])
            self.assert_rng(rng)
            for name, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, original[name], rtol=0, atol=0)

    def test_preinstall_gate_accepts_exact_relative_error_limit(self):
        import efficient_llm.training.peft.factor_balance as balance_module  # noqa: E402
        original_balance = balance_module.balance_lora_factors_per_rank_l2
        def boundary_report(*args, **kwargs):
            new_a, new_b, report = original_balance(*args, **kwargs)
            report["layer"]["ba_invariance"]["relative_error"] = 1e-5
            for rank in report["per_rank"]:
                rank["outer_product_invariance"]["relative_error"] = 1e-5
            return new_a, new_b, report
        with mock.patch("efficient_llm.training.peft.factor_balance.balance_lora_factors_per_rank_l2", side_effect=boundary_report):
            report = balance_model_lora_factors_per_rank_l2(self.model())
        self.assertTrue(report["installation_validation"]["passed"])
        self.assertEqual(report["installation_validation"]["relative_tolerance"], 1e-5)

    def test_non_target_existing_gradient_and_unsupported_layers_are_rejected(self):
        model = self.model()
        model[0].base_layer.bias.grad = torch.zeros_like(model[0].base_layer.bias)
        gradient = model[0].base_layer.bias.grad
        with self.assertRaisesRegex(FactorBalanceError, "existing_parameter_gradient"):
            balance_model_lora_factors_per_rank_l2(model)
        self.assertIs(model[0].base_layer.bias.grad, gradient)
        mutations = [lambda m: m.double(),
                     lambda m: setattr(m[0], "fan_in_fan_out", True),
                     lambda m: m[0].enable_adapters(False),
                     lambda m: setattr(m[0], "use_dora", {"default": True})]
        for mutate in mutations:
            model = self.model()
            mutate(model)
            with self.assertRaises(FactorBalanceError):
                balance_model_lora_factors_per_rank_l2(model)
        with self.assertRaises(FactorBalanceError):
            balance_model_lora_factors_per_rank_l2(self.model(), target_modules=["missing"])
        with self.assertRaises(FactorBalanceError):
            balance_model_lora_factors_per_rank_l2(self.model(), target_modules=["0", "0"])

if __name__ == "__main__":
    unittest.main()
