"""Mathematical CPU toys only: no downloads or training experiments."""
import copy
import gc
import json
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.tara import StreamingCovariance, initialize_tara, tara_factors  # noqa: E402

class ToyAdapter(nn.Module):
    def __init__(self, scaling):
        super().__init__()
        self.base_layer = nn.Linear(3, 3, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(3, 2, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(2, 3, bias=False)})
        nn.init.zeros_(self.lora_B["default"].weight)
        self.scaling = {"default": scaling}
        self.dropout = nn.Dropout(0.8)

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](self.dropout(x)))

class ToyModel(nn.Module):
    def __init__(self, scaling=2.0):
        super().__init__()
        self.embedding = nn.Embedding(7, 3)
        self.first = ToyAdapter(scaling)
        self.second = ToyAdapter(scaling)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, labels):
        output = self.second(torch.tanh(self.first(self.embedding(input_ids))))
        return SimpleNamespace(loss=((output - labels) ** 2).sum(), logits=output)

class TestTaRA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.w = torch.randn(3, 4)
        self.x = torch.randn(9, 4)
        self.g = torch.randn(9, 3)

    def test_streaming_covariance_is_uncentered_token_outer_product_sum(self):
        stream = StreamingCovariance(4)
        stream.update(self.x[:4].reshape(2, 2, 4))
        stream.update(self.x[4:])
        torch.testing.assert_close(stream.matrix, self.x.T @ self.x)
        self.assertEqual(stream.count, 9)
        self.assertEqual(stream.matrix.dtype, torch.float32)

    def test_mapping_and_fixed_mean_singular_damping(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        a, b, residual, report = tara_factors(self.w, cx, cg, 2)
        dx = cx + .01 * torch.linalg.svdvals(cx).mean() * torch.eye(4)
        dg = cg + .01 * torch.linalg.svdvals(cg).mean() * torch.eye(3)
        u, s, vh = torch.linalg.svd(dg @ self.w @ dx, full_matrices=False)
        target = (u[:, :2] * s[:2]) @ vh[:2]
        torch.testing.assert_close(dg @ b @ a @ dx, target, atol=2e-4, rtol=3e-5)
        torch.testing.assert_close(residual + b @ a, self.w)
        self.assertAlmostEqual(report["cov_x"]["damping"], float(.01 * torch.linalg.svdvals(cx).mean()))
        self.assertLess(report["mapping_relative_error"], 1e-5)

    def test_arbitrary_positive_peft_scaling_preserves_same_component(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        a0, b0, r0, _ = tara_factors(self.w, cx, cg, 2)
        for scaling in (.03125, .3, 2., 16., 100.):
            a, b, residual, _ = tara_factors(self.w, cx, cg, 2, scaling)
            torch.testing.assert_close(scaling * b @ a, b0 @ a0, atol=1e-6, rtol=2e-5)
            torch.testing.assert_close(residual, r0, atol=1e-6, rtol=2e-5)
            torch.testing.assert_close(residual + scaling * b @ a, self.w)

    def test_covariance_homogeneity_preserves_common_scale_but_changes_factor_gauge(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        a0, b0, residual0, _ = tara_factors(self.w, cx, cg, 2)
        # Simultaneous positive normalization is homogeneous, including damping.
        common = 4.
        a, b, residual, _ = tara_factors(self.w, common * cx, common * cg, 2)
        # Singular vectors are only unique up to a shared sign per component.
        signs = torch.sign((a * a0).sum(dim=1))
        torch.testing.assert_close(signs[:, None] * a, a0, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(b * signs[None, :], b0, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(b @ a, b0 @ a0, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(residual, residual0, atol=1e-6, rtol=2e-5)
        # Independent reciprocal scales leave BA unchanged, NOT the factors or
        # the Euclidean gradient geometry. This verifies a formula, not a fix.
        x_scale, g_scale = 4., .25
        a, b, residual, _ = tara_factors(self.w, x_scale * cx, g_scale * cg, 2)
        signs = torch.sign((a * a0).sum(dim=1))
        torch.testing.assert_close(signs[:, None] * a, (g_scale / x_scale) ** .5 * a0,
                                   atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(b * signs[None, :], (x_scale / g_scale) ** .5 * b0,
                                   atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(b @ a, b0 @ a0, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(residual, residual0, atol=1e-6, rtol=2e-5)

    def test_rank_deficient_nonzero_covariances_are_damped(self):
        cx = torch.diag(torch.tensor([2., 0., 0., 0.]))
        cg = torch.diag(torch.tensor([3., 0., 0.]))
        a, b, residual, report = tara_factors(self.w, cx, cg, 2, .7)
        self.assertGreater(report["cov_x"]["damped_min_singular"], 0)
        self.assertGreater(report["cov_g"]["damped_min_singular"], 0)
        for key in ("cov_x", "cov_g"):
            self.assertEqual(report[key]["raw_numerical_rank"], 1)
            self.assertTrue(report[key]["raw_singular"])
            self.assertEqual(report[key]["raw_condition_number"], "inf")
            self.assertGreater(report[key]["raw_rank_tolerance"], 0)
        json.dumps(report, allow_nan=False)
        torch.testing.assert_close(residual + .7 * (b @ a), self.w)
        self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())

    def test_zero_statistics_and_bad_scaling_rejected(self):
        for scaling in (0., -1., float("nan")):
            with self.assertRaises(ValueError):
                tara_factors(self.w, torch.eye(4), torch.eye(3), 2, scaling)
        with self.assertRaisesRegex(ValueError, "Zero covariance"):
            tara_factors(self.w, torch.zeros(4, 4), torch.eye(3), 2)

    def test_hooks_frozen_parameters_output_gradient_and_original_function_groups(self):
        model = ToyModel()
        batches = [{"input_ids": torch.tensor([[0, 1, 2], [3, 4, 5]]),
                    "labels": torch.randn(2, 3, 3)}]
        model.eval()
        with torch.no_grad():
            reference = model(**batches[0]).logits.clone()
        # Compute exact input/output gradient second moments independently.
        x = model.embedding(batches[0]["input_ids"]).detach().requires_grad_(True)
        first_out = model.first(x)
        first_out.retain_grad()
        result = model.second(torch.tanh(first_out))
        ((result - batches[0]["labels"]) ** 2).sum().backward()
        expected_x = x.detach().reshape(-1, 3)
        expected_g = first_out.grad.reshape(-1, 3)
        expected = tara_factors(model.first.base_layer.weight,
                                expected_x.T @ expected_x, expected_g.T @ expected_g, 2, 2.)
        model.zero_grad(set_to_none=True)
        original = {n: p.detach().clone() for n, p in model.named_parameters()}
        flags = [p.requires_grad for p in model.parameters()]
        model.train()
        seen = []
        def loss_fn(m, batch):
            self.assertFalse(any(layer.training for layer in m.modules()))
            self.assertFalse(any(p.requires_grad for p in m.parameters()))
            for n, p in m.named_parameters():
                torch.testing.assert_close(p, original[n], rtol=0, atol=0)
            seen.append(True)
            return m(**batch).loss
        report = initialize_tara(model, batches, group_size=1, loss_fn=loss_fn)
        self.assertEqual(len(seen), 2)
        self.assertTrue(model.training)
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        torch.testing.assert_close(model.first.lora_A["default"].weight, expected[0])
        torch.testing.assert_close(model.first.lora_B["default"].weight, expected[1])
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(**batches[0]).logits, reference, atol=2e-6, rtol=1e-5)
        self.assertTrue(report["requires_residual_base_save"])
        self.assertEqual(report["modules"]["first"]["gradient_rows"], 6)
        self.assertEqual(len(model.embedding._forward_hooks), 0)
        self.assertEqual(len(model.first.base_layer._forward_hooks), 0)

    def test_failure_restores_flags_and_removes_hooks_without_mutation(self):
        model = ToyModel().train()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        flags = [p.requires_grad for p in model.parameters()]
        with self.assertRaises(ValueError):
            initialize_tara(model, [], group_size=1)
        self.assertTrue(model.training)
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
        self.assertEqual(len(model.embedding._forward_hooks), 0)
        self.assertEqual(len(model.first.base_layer._forward_hooks), 0)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_streaming_rejects_wrong_last_axis_and_never_retains_graph(self):
        stream = StreamingCovariance(4)
        for bad in (torch.ones(2, 6), torch.tensor(1.), torch.ones(1, 4, dtype=torch.int64),
                    torch.ones(1, 4, dtype=torch.complex64), torch.full((1, 4), float("inf"))):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                with self.assertRaises(ValueError):
                    stream.update(bad)
        self.assertEqual(stream.count, 0)
        source = torch.randn(2, 4, requires_grad=True)
        reference = weakref.ref(source)
        stream.update(source)
        del source
        gc.collect()
        self.assertIsNone(reference())
        self.assertIsNone(stream.matrix.grad_fn)
        self.assertFalse(stream.matrix.requires_grad)
        for invalid in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                StreamingCovariance(invalid)

    def test_one_eigensolve_per_covariance_and_exact_weighted_svd(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        with (mock.patch("torch.linalg.eigvalsh", wraps=torch.linalg.eigvalsh) as eigen,
              mock.patch("torch.linalg.svd", wraps=torch.linalg.svd) as svd,
              mock.patch("torch.linalg.svdvals", side_effect=AssertionError("Repeated SVD"))):
            _, _, _, report = tara_factors(self.w, cx, cg, 2)
        self.assertEqual(eigen.call_count, 2)
        self.assertEqual(svd.call_count, 1)
        self.assertFalse(svd.call_args.kwargs["full_matrices"])
        for key, covariance in (("cov_x", cx), ("cov_g", cg)):
            expected = torch.linalg.svdvals(covariance)
            self.assertAlmostEqual(report[key]["mean_singular_value"], float(expected.mean()), places=5)
            self.assertEqual(report[key]["raw_numerical_rank"], covariance.shape[0])
            self.assertFalse(report[key]["raw_singular"])
            self.assertAlmostEqual(report[key]["raw_condition_number"],
                                   float(expected.max() / expected.min()), places=4)
        self.assertGreaterEqual(report["weighted_svd_seconds"], 0)
        self.assertGreaterEqual(report["total_seconds"], report["weighted_svd_seconds"])

    def test_shapes_full_rank_and_zero_weight_are_strict_json(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        a, b, residual, report = tara_factors(self.w, cx, cg, 3, 4.)
        torch.testing.assert_close(4. * b @ a, self.w, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(residual, torch.zeros_like(self.w), atol=2e-6, rtol=0)
        self.assertEqual(report["shapes"], {"weight": [3, 4], "cov_x": [4, 4], "cov_g": [3, 3],
                                            "factor_a": [3, 4], "factor_b": [3, 3], "residual": [3, 4]})
        self.assertEqual(report["cov_x"]["shape"], [4, 4])
        json.dumps(report, allow_nan=False)
        a, b, residual, report = tara_factors(torch.zeros_like(self.w), cx, cg, 2)
        self.assertEqual(report["weighted_spectrum"]["numerical_rank"], 0)
        self.assertEqual(report["weighted_spectrum"]["condition_number"], "inf")
        self.assertEqual(report["mapping_relative_error"], 0)
        self.assertTrue(all(torch.count_nonzero(t) == 0 for t in (a, b, residual)))
        json.dumps(report, allow_nan=False)

    def test_inputs_not_mutated_and_outputs_have_no_autograd_graph(self):
        weight = self.w.clone().requires_grad_()
        cx = (self.x.T @ self.x).requires_grad_()
        cg = (self.g.T @ self.g).requires_grad_()
        originals = [t.detach().clone() for t in (weight, cx, cg)]
        a, b, residual, _ = tara_factors(weight, cx, cg, 2)
        for tensor, original in zip((weight, cx, cg), originals):
            torch.testing.assert_close(tensor, original, atol=0, rtol=0)
            self.assertIsNone(tensor.grad)
        self.assertTrue(all(not t.requires_grad and t.grad_fn is None for t in (a, b, residual)))

    def test_numerically_rank_deficient_nonzero_eigenvalue_is_reported_singular(self):
        cx = torch.diag(torch.tensor([2., 1., 1e-12, 1e-15]))
        _, _, _, report = tara_factors(self.w, cx, torch.eye(3), 2)
        self.assertEqual(report["cov_x"]["raw_numerical_rank"], 2)
        self.assertGreater(report["cov_x"]["raw_min_singular"], 0)
        self.assertEqual(report["cov_x"]["raw_condition_number"], "inf")

    def test_invalid_rank_shape_and_covariance_inputs_rejected(self):
        for rank in (0, -1, 4, 1.5, True):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                tara_factors(self.w, torch.eye(4), torch.eye(3), rank)
        for bad_cov in (torch.eye(3), torch.ones(4, 3), torch.eye(4, dtype=torch.int64),
                        torch.full((4, 4), float("nan")), torch.diag(torch.tensor([1., 1., 1., -1.]))):
            with self.subTest(shape=bad_cov.shape, dtype=bad_cov.dtype), self.assertRaises(ValueError):
                tara_factors(self.w, bad_cov, torch.eye(3), 2)
        asymmetric = torch.eye(4)
        asymmetric[0, 1] = 1
        with self.assertRaisesRegex(ValueError, "symmetric"):
            tara_factors(self.w, asymmetric, torch.eye(3), 2)
        for weight in (torch.full((3, 4), float("inf")), self.w.to(torch.int64), self.w.to(torch.complex64)):
            with self.assertRaises(ValueError):
                tara_factors(weight, torch.eye(4), torch.eye(3), 2)

    def test_explicit_groups_match_single_group_and_report_memory_passes(self):
        batches = [{"input_ids": torch.tensor([[0, 1, 2], [3, 4, 5]]),
                    "labels": torch.randn(2, 3, 3)}]
        first = ToyModel()
        second = copy.deepcopy(first)
        grouped = initialize_tara(first, batches, target_groups=[["second"], ["first"]])
        single = initialize_tara(second, batches, group_size=2)
        for key, tensor in first.state_dict().items():
            torch.testing.assert_close(tensor, second.state_dict()[key], atol=0, rtol=0)
        self.assertEqual(grouped["target_groups"], [["second"], ["first"]])
        self.assertEqual(grouped["calibration_passes"], 2)
        self.assertEqual(single["calibration_passes"], 1)
        self.assertEqual(grouped["peak_covariance_bytes"], 2 * 3 * 3 * 4)
        self.assertEqual(single["peak_covariance_bytes"], 2 * grouped["peak_covariance_bytes"])
        self.assertEqual(grouped["modules"]["first"]["group_index"], 1)
        self.assertEqual(len(grouped["groups"]), 2)
        for group in grouped["groups"]:
            self.assertGreaterEqual(group["calibration_collect_seconds"], 0)
            self.assertGreaterEqual(group["factorization_seconds"], 0)
            self.assertEqual(group["covariance_bytes"], grouped["peak_covariance_bytes"])
        self.assertEqual(grouped["calibration_collect_seconds"],
                         sum(g["calibration_collect_seconds"] for g in grouped["groups"]))
        self.assertEqual(grouped["factorization_seconds"],
                         sum(g["factorization_seconds"] for g in grouped["groups"]))
        self.assertGreaterEqual(grouped["init_seconds"], grouped["calibration_collect_seconds"] +
                                grouped["factorization_seconds"])
        json.dumps(grouped, allow_nan=False)

    def test_explicit_groups_validate_exact_partition_before_forward(self):
        for groups in ([], [[]], [["first"]], [["first", "second", "first"]],
                       [["first", "unknown"]], ["first", "second"], [[1, "second"]]):
            model = ToyModel()
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                initialize_tara(model, [], target_groups=groups)
            self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules()))
        for group_size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                initialize_tara(ToyModel(), [], group_size=group_size)
        with self.assertRaisesRegex(ValueError, "iterator"):
            initialize_tara(ToyModel(), iter([]))
        with self.assertRaisesRegex(ValueError, "inference_mode"):
            with torch.inference_mode():
                initialize_tara(ToyModel(), [])

    def test_no_embedding_required_and_caller_input_flags_unchanged(self):
        model = nn.Sequential(ToyAdapter(.25))
        observations = torch.randn(2, 3, 3)
        model.eval()
        with torch.no_grad():
            reference = model(observations).clone()
        report = initialize_tara(model, [observations], loss_fn=lambda m, x: m(x).square().sum())
        self.assertFalse(observations.requires_grad)
        self.assertEqual(report["modules"]["0"]["gradient_rows"], 6)
        with torch.no_grad():
            torch.testing.assert_close(model(observations), reference, atol=2e-6, rtol=1e-5)
        # Keyword Linear inputs exercise the with_kwargs hooks as well.
        class KeywordAdapter(ToyAdapter):
            def forward(self, x):
                return self.base_layer(input=x) + self.scaling["default"] * self.lora_B["default"](
                    self.lora_A["default"](x))
        keyword_model = nn.Sequential(KeywordAdapter(.5))
        initialize_tara(keyword_model, [observations], loss_fn=lambda m, x: m(x).square().sum())
        self.assertFalse(observations.requires_grad)

    def test_mixed_training_flags_requires_grad_and_preexisting_grads_restored(self):
        model = ToyModel().train()
        model.first.eval()
        parameters = list(model.parameters())
        for i, parameter in enumerate(parameters):
            parameter.requires_grad_(i % 2 == 0)
            parameter.grad = torch.full_like(parameter, i + 1.)
        flags = {layer: layer.training for layer in model.modules()}
        requires = [p.requires_grad for p in parameters]
        gradients = [p.grad for p in parameters]
        gradient_values = [p.grad.clone() for p in parameters]
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        with torch.no_grad():
            initialize_tara(model, batches)
        self.assertEqual(flags, {layer: layer.training for layer in model.modules()})
        self.assertEqual(requires, [p.requires_grad for p in parameters])
        for parameter, gradient, value in zip(parameters, gradients, gradient_values):
            self.assertIs(parameter.grad, gradient)
            torch.testing.assert_close(parameter.grad, value, atol=0, rtol=0)
        self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules()))

    def test_later_group_failure_never_installs_pending_factors(self):
        model = ToyModel().train()
        model.second.eval()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        flags = {layer: layer.training for layer in model.modules()}
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        calls = 0
        def loss_fn(m, batch):
            nonlocal calls
            calls += 1
            return m(**batch).loss if calls == 1 else torch.tensor(float("nan"))
        with self.assertRaisesRegex(ValueError, "finite scalar"):
            initialize_tara(model, batches, group_size=1, loss_fn=loss_fn)
        self.assertEqual(calls, 2)
        self.assertEqual(flags, {layer: layer.training for layer in model.modules()})
        self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules()))
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, state[key], atol=0, rtol=0)

    def test_missing_output_gradient_and_bad_loss_remove_hooks_without_mutation(self):
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        for detached in (True, False):
            model = ToyModel()
            state = {key: value.clone() for key, value in model.state_dict().items()}
            def loss_fn(m, batch):
                m(**batch)
                return torch.tensor(1., requires_grad=True) if detached else 1.
            with self.assertRaises(ValueError):
                initialize_tara(model, batches, loss_fn=loss_fn)
            self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules()))
            for key, tensor in model.state_dict().items():
                torch.testing.assert_close(tensor, state[key], atol=0, rtol=0)

    def test_group_covariances_are_released_before_next_group(self):
        model = ToyModel()
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        references, counts = [], []
        def covariance_factory(*args, **kwargs):
            covariance = StreamingCovariance(*args, **kwargs)
            references.append(weakref.ref(covariance.matrix))
            counts.append(sum(reference() is not None for reference in references))
            return covariance
        with mock.patch("efficient_llm.training.peft.tara.StreamingCovariance", side_effect=covariance_factory):
            initialize_tara(model, batches, group_size=1)
        self.assertEqual(counts, [1, 2, 1, 2])
        self.assertTrue(all(reference() is None for reference in references))

    def test_real_peft_linear_toy_and_rslora_scaling(self):
        # Instantiate only tiny local layers: no config/model downloads.
        from peft.tuners.lora.layer import Linear as PeftLinear
        for use_rslora in (False, True):
            model = nn.Sequential(PeftLinear(nn.Linear(4, 3, bias=True), "default", r=2,
                                            lora_alpha=7, lora_dropout=.4,
                                            use_rslora=use_rslora)).eval()
            observations = torch.randn(2, 3, 4)
            with torch.no_grad():
                reference = model(observations).clone()
            flags = [p.requires_grad for p in model.parameters()]
            bias = model[0].base_layer.bias.detach().clone()
            report = initialize_tara(model, [observations], loss_fn=lambda m, x: m(x).square().sum())
            expected_scaling = 7 / (2 ** .5 if use_rslora else 2)
            self.assertEqual(report["modules"]["0"]["scaling"], expected_scaling)
            with torch.no_grad():
                torch.testing.assert_close(model(observations), reference, atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(model[0].base_layer.bias, bias, atol=0, rtol=0)
            self.assertEqual(flags, [p.requires_grad for p in model.parameters()])
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_progress_event_order_json_schema_and_unchanged_mathematics(self):
        model = ToyModel()
        baseline = copy.deepcopy(model)
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)},
                   {"input_ids": torch.tensor([[3, 4, 5]]), "labels": torch.randn(1, 3, 3)}]
        original = {key: value.clone() for key, value in model.state_dict().items()}
        events = []
        def observe(event):
            json.dumps(event, allow_nan=False)
            events.append(copy.deepcopy(event))
            if event["event"] != "all_installed":
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, original[key], atol=0, rtol=0)
            else:
                self.assertTrue(torch.count_nonzero(model.first.lora_B["default"].weight))
            # Observer-owned annotations must not corrupt groups/reports.
            event["target_modules"].clear()
            if event["event"] == "module_factorization_complete":
                event["cov_x"]["damping"] = -123
                event["cov_x"]["shape"][0] = -1
        report = initialize_tara(model, batches, progress_callback=observe)
        initialize_tara(baseline, batches)
        pattern = ["group_start", "sample_backward_complete", "sample_backward_complete",
                   "module_factorization_complete", "group_end"]
        self.assertEqual([event["event"] for event in events], pattern * 2 + ["all_installed"])
        elapsed = [event["elapsed_seconds"] for event in events]
        self.assertEqual(elapsed, sorted(elapsed))
        for event in events:
            self.assertEqual(event["schema_version"], 1)
            self.assertEqual(event["total_groups"], 2)
            self.assertEqual(event["total_samples"], 2)
            self.assertGreaterEqual(event["elapsed_seconds"], 0)
        self.assertEqual([event["sample_index"] for event in events
                          if event["event"] == "sample_backward_complete"], [1, 2, 1, 2])
        self.assertEqual(events[-1]["installed_modules"], 2)
        self.assertIsNone(events[-1]["group_index"])
        self.assertEqual(report["target_groups"], [["first"], ["second"]])
        for event in events:
            if event["event"] == "module_factorization_complete":
                layer_report = report["modules"][event["target_name"]]
                for key in ("cov_x", "cov_g", "svd_success", "factor_a_norm", "factor_b_norm",
                            "effective_ba_norm", "weighted_svd_seconds", "total_seconds"):
                    self.assertEqual(event[key], layer_report[key])
                self.assertTrue(event["svd_success"])
                self.assertGreater(event["cov_x"]["damping"], 0)
                module = dict(model.named_modules())[event["target_name"]]
                effective = module.scaling["default"] * (module.lora_B["default"].weight @
                                                          module.lora_A["default"].weight)
                self.assertAlmostEqual(event["effective_ba_norm"],
                                       float(torch.linalg.vector_norm(effective.detach(), dtype=torch.float64)))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, baseline.state_dict()[key], atol=0, rtol=0)

    def test_progress_reiterable_without_length_reports_unknown_total(self):
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        class UnsizedBatches:
            def __iter__(self):
                return iter(batches)
        events = []
        initialize_tara(ToyModel(), UnsizedBatches(), progress_callback=events.append)
        self.assertTrue(all(event["total_samples"] is None for event in events))
        with self.assertRaisesRegex(ValueError, "progress_callback"):
            initialize_tara(ToyModel(), batches, progress_callback=[])

    def test_progress_callback_exception_restores_state_and_preinstall_atomicity(self):
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        for failing_event in ("group_start", "sample_backward_complete", "module_factorization_complete",
                              "group_end", "all_installed"):
            model = ToyModel().train()
            model.second.eval()
            parameters = list(model.parameters())
            for index, parameter in enumerate(parameters):
                parameter.requires_grad_(index % 2 == 0)
                parameter.grad = torch.full_like(parameter, index + 1.)
            original = {key: value.clone() for key, value in model.state_dict().items()}
            flags = {module: module.training for module in model.modules()}
            requires = [parameter.requires_grad for parameter in parameters]
            gradients = [parameter.grad for parameter in parameters]
            gradient_values = [gradient.clone() for gradient in gradients]
            sentinel = RuntimeError("observer guard stop")
            seen = []
            def observe(event):
                seen.append(event["event"])
                # Fail in group 2 to cover already-pending group-1 factors.
                if event["event"] == failing_event and (event["group_index"] == 1 or
                                                         failing_event == "all_installed"):
                    raise sentinel
            with self.subTest(event=failing_event), self.assertRaises(RuntimeError) as caught:
                initialize_tara(model, batches, progress_callback=observe)
            self.assertIs(caught.exception, sentinel)
            self.assertEqual(flags, {module: module.training for module in model.modules()})
            self.assertEqual(requires, [parameter.requires_grad for parameter in parameters])
            self.assertFalse(any(module._forward_hooks or module._forward_pre_hooks
                                 for module in model.modules()))
            for parameter, gradient, value in zip(parameters, gradients, gradient_values):
                self.assertIs(parameter.grad, gradient)
                torch.testing.assert_close(parameter.grad, value, atol=0, rtol=0)
            if failing_event != "all_installed":
                self.assertNotIn("all_installed", seen)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, original[key], atol=0, rtol=0)
            else:
                # This is explicitly a post-install notification, not rollback.
                self.assertTrue(torch.count_nonzero(model.first.lora_B["default"].weight))
                self.assertTrue(torch.count_nonzero(model.second.lora_B["default"].weight))

    def test_nonfinite_weighted_singular_values_are_rejected_before_solve(self):
        cx, cg = self.x.T @ self.x, self.g.T @ self.g
        u, singular, vh = torch.linalg.svd(cg @ self.w @ cx, full_matrices=False)
        for invalid in (float("nan"), float("inf")):
            bad = singular.clone()
            bad[-1] = invalid
            with (self.subTest(value=invalid),
                  mock.patch("torch.linalg.svd", return_value=(u, bad, vh)),
                  mock.patch("torch.linalg.solve") as solve):
                with self.assertRaisesRegex(ValueError, "Nonfinite weighted singular values"):
                    tara_factors(self.w, cx, cg, 2)
                solve.assert_not_called()

    def test_svd_and_solve_failures_propagate_without_installing_or_leaking_hooks(self):
        batches = [{"input_ids": torch.tensor([[0, 1, 2]]), "labels": torch.randn(1, 3, 3)}]
        for operation in ("torch.linalg.svd", "torch.linalg.solve"):
            model = ToyModel().train()
            state = {key: value.clone() for key, value in model.state_dict().items()}
            flags = [parameter.requires_grad for parameter in model.parameters()]
            events = []
            sentinel = RuntimeError("linear algebra failed")
            with mock.patch(operation, side_effect=sentinel), self.assertRaises(RuntimeError) as caught:
                initialize_tara(model, batches, progress_callback=events.append)
            self.assertIs(caught.exception, sentinel)
            self.assertTrue(model.training)
            self.assertEqual(flags, [parameter.requires_grad for parameter in model.parameters()])
            self.assertFalse(any(module._forward_hooks or module._forward_pre_hooks
                                 for module in model.modules()))
            self.assertFalse(any(event["event"] in ("module_factorization_complete", "all_installed")
                                 for event in events))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, state[key], atol=0, rtol=0)

    def test_invalid_adapter_configuration_fails_before_calibration(self):
        mutations = [
            lambda m: setattr(m.first, "merged", True),
            lambda m: setattr(m.first, "fan_in_fan_out", True),
            lambda m: setattr(m.first, "use_dora", {"default": True}),
            lambda m: setattr(m.first, "disable_adapters", True),
            lambda m: setattr(m.first, "active_adapters", ["other"]),
            lambda m: m.first.scaling.update(default=0.),
            lambda m: setattr(m.first.lora_A["default"], "bias", nn.Parameter(torch.zeros(2))),
            lambda m: setattr(m.first.lora_B["default"], "weight", nn.Parameter(torch.ones(3, 2))),
            lambda m: setattr(m.first.lora_A["default"], "weight", nn.Parameter(torch.ones(2, 4))),
            lambda m: setattr(m.second.base_layer, "weight", m.first.base_layer.weight),
            lambda m: m.first.base_layer.half(),
        ]
        for mutation in mutations:
            model = ToyModel()
            mutation(model)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                initialize_tara(model, [])
            self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks for layer in model.modules()))
        with self.assertRaises(ValueError):
            initialize_tara(ToyModel(), [], target_modules=["missing"])
        with self.assertRaises(ValueError):
            initialize_tara(ToyModel(), [], target_modules="first")

if __name__ == "__main__":
    unittest.main()
