"""CPU-only mathematical toys. No model downloads or training/evaluation runs."""
import copy
import json
import unittest
from types import SimpleNamespace

import torch
from torch import nn

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.diagnostics import StreamingWeightGradient, compare_lora_gradient_alignment, effective_weight_direction, gradient_alignment_diagnostics  # noqa: E402

class ToyAdapter(nn.Module):
    def __init__(self, width=3, rank=2, scaling=1.7):
        super().__init__()
        self.base_layer = nn.Linear(width, width, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(width, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, width, bias=False)})
        self.scaling = {"default": scaling}
        self.dropout = nn.Dropout(.8)

    def forward(self, x):
        return self.base_layer(x) + self.scaling["default"] * self.lora_B["default"](
            self.lora_A["default"](self.dropout(x)))

class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 3)
        self.first = ToyAdapter()
        self.second = ToyAdapter()

    def forward(self, input_ids, labels):
        out = self.second(torch.tanh(self.first(self.embedding(input_ids))))
        return SimpleNamespace(loss=((out - labels) ** 2).mean(), logits=out)

class TestDirections(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(324)

    def test_streamed_gradient_matches_real_autograd_weight_gradient(self):
        layer = nn.Linear(4, 3, bias=True).double()
        x = torch.randn(2, 5, 4, dtype=torch.float64)
        target = torch.randn(2, 5, 3, dtype=torch.float64)
        y = layer(x)
        y.retain_grad()
        # A masked mean demonstrates no extra token normalization belongs here.
        mask = torch.tensor([[1., 1., 0., 0., 0.], [1., 0., 1., 0., 1.]]).unsqueeze(-1)
        loss = (((y - target) ** 2) * mask).mean()
        loss.backward()
        stream = StreamingWeightGradient(3, 4, dtype=torch.float64)
        stream.update(x[:1], y.grad[:1])
        stream.update(x[1:], y.grad[1:])
        torch.testing.assert_close(stream.matrix, layer.weight.grad, atol=1e-14, rtol=1e-14)
        self.assertEqual((stream.rows, stream.calls), (10, 2))

    def test_factor_autograd_and_finite_difference_effective_direction(self):
        for scaling in (.1, 1., 4.3):
            a = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
            b = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
            w = torch.randn(3, 4, dtype=torch.float64)
            x = torch.randn(7, 4, dtype=torch.float64)
            target = torch.randn(7, 3, dtype=torch.float64)
            effective = w + scaling * (b @ a)
            loss = ((x @ effective.T - target) ** 2).mean()
            g, ga, gb = torch.autograd.grad(loss, (effective, a, b))
            torch.testing.assert_close(ga, scaling * (b.T @ g))
            torch.testing.assert_close(gb, scaling * (g @ a.T))
            direction = effective_weight_direction(a, b, ga, gb, scaling)
            eps = 1e-6
            # Symmetric finite difference cancels the quadratic cross term.
            plus = scaling * ((b + eps * gb) @ (a + eps * ga))
            minus = scaling * ((b - eps * gb) @ (a - eps * ga))
            torch.testing.assert_close((plus - minus) / (2 * eps), direction,
                                       atol=1e-8, rtol=1e-8)
            update = effective_weight_direction(a, b, ga, gb, scaling, update=True)
            torch.testing.assert_close(update, -direction)
            # A finite SGD step includes +eta**2*s*gradB@gradA.
            eta = 1e-3
            changed = scaling * ((b - eta * gb) @ (a - eta * ga) - b @ a)
            torch.testing.assert_close(changed, eta * update + eta**2 * scaling * (gb @ ga))
            self.assertFalse(direction.requires_grad)

    def test_bad_shapes_nonfinite_and_scaling(self):
        a, b = torch.ones(2, 4), torch.ones(3, 2)
        for scale in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                effective_weight_direction(a, b, a, b, scale)
        with self.assertRaisesRegex(ValueError, "shapes"):
            effective_weight_direction(a, b, torch.ones(1, 4), b)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            effective_weight_direction(a, b, a * float("nan"), b)
        with self.assertRaisesRegex(ValueError, "shapes"):
            StreamingWeightGradient(3, 4).update(torch.ones(2, 4), torch.ones(3, 3))

class TestDiagnostics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.model = ToyModel().double()
        self.batches = [{"input_ids": torch.tensor([[0, 1, 2], [3, 4, 5]]),
                         "labels": torch.randn(2, 3, 3, dtype=torch.float64)}
                        for _ in range(3)]

    def _expected_cosine(self, name, batch):
        model = copy.deepcopy(self.model).eval()
        module = getattr(model, name)
        loss = model(**batch).loss
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        g, ga, gb = torch.autograd.grad(loss, (module.base_layer.weight, a, b))
        direction = effective_weight_direction(a, b, ga, gb, module.scaling["default"])
        return float(torch.nn.functional.cosine_similarity(g.flatten(), direction.flatten(), dim=0))

    def test_hooks_match_autograd_per_layer_per_batch_and_default_limit(self):
        report = gradient_alignment_diagnostics(self.model, self.batches)
        self.assertEqual(report["batches"], 2)
        self.assertEqual(report["summary"]["valid_cosines"], 2)
        self.assertEqual(report["summary"]["unit"], "layer")
        self.assertEqual(report["observation_summary"]["valid_cosines"], 4)
        for name in ("first", "second"):
            records = report["modules"][name]["observations"]
            for index, record in enumerate(records):
                expected = self._expected_cosine(name, self.batches[index])
                self.assertAlmostEqual(record["cosine_positive_gradient"], expected, places=12)
                self.assertAlmostEqual(record["cosine_negative_update_vs_full_gradient"], -expected, places=12)
                self.assertEqual(record["rows"], 6)
        self.assertIn("not Adam", report["negative_update"])
        json.dumps(report, allow_nan=False)

    def test_float32_vanilla_zero_b_and_summary_quantiles(self):
        model = self.model.float()
        nn.init.zeros_(model.first.lora_B["default"].weight)
        report = gradient_alignment_diagnostics(model, self.batches)
        first = report["modules"]["first"]["observations"][0]
        self.assertFalse(first["zero_effective_gradient"])
        self.assertGreater(first["cosine_positive_gradient"], 0)
        values = torch.tensor([layer["cosine_similarity"]
                    for layer in report["modules"].values()], dtype=torch.float64)
        summary = report["summary"]
        self.assertAlmostEqual(summary["mean"], float(values.mean()), places=14)
        for key, q in (("median", .5), ("p10", .1), ("p90", .9)):
            self.assertAlmostEqual(summary[key], float(torch.quantile(values, q)), places=14)

    def test_layer_cosine_uses_summed_gradients_not_mean_batch_cosines(self):
        model = nn.ModuleDict({"layer": ToyAdapter(width=2, rank=1, scaling=1.)}).double().eval()
        module = model["layer"]
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        with torch.no_grad():
            a.copy_(torch.tensor([[1., 0.]], dtype=torch.float64))
            b.copy_(torch.tensor([[0.], [1.]], dtype=torch.float64))
        gradients = [torch.eye(2, dtype=torch.float64),
                     torch.tensor([[1., 1.], [0., 0.]], dtype=torch.float64)]
        x = torch.eye(2, dtype=torch.float64)
        loss_fn = lambda m, g: (m["layer"](x) * g.T).sum()
        # Independently differentiate the SUMMED objective on the actual factors.
        total_loss = sum(loss_fn(model, g) for g in gradients)
        full_g, ga, gb = torch.autograd.grad(total_loss, (module.base_layer.weight, a, b))
        torch.testing.assert_close(full_g, sum(gradients))
        direction = effective_weight_direction(a, b, ga, gb)
        expected = float(torch.nn.functional.cosine_similarity(
            full_g.flatten(), direction.flatten(), dim=0))
        report = gradient_alignment_diagnostics(model, gradients, ["layer"], loss_fn=loss_fn)
        layer = report["modules"]["layer"]
        batch_cosine_mean = sum(r["cosine_positive_gradient"] for r in layer["observations"]) / 2
        self.assertGreater(abs(expected - batch_cosine_mean), .05)
        self.assertAlmostEqual(layer["cosine_similarity"], expected, places=14)
        self.assertAlmostEqual(report["summary"]["mean"], expected, places=14)
        self.assertAlmostEqual(report["observation_summary"]["mean"], batch_cosine_mean, places=14)
        self.assertAlmostEqual(layer["observation_summary"]["mean"], batch_cosine_mean, places=14)
        self.assertAlmostEqual(layer["aggregate"]["full_weight_gradient_norm"],
                               float(torch.linalg.vector_norm(full_g)), places=14)
        self.assertEqual(report["summary"]["layers"], 1)
        self.assertEqual(report["summary"]["observations"], 1)
        self.assertEqual(report["observation_summary"]["observations"], 2)

    def test_group_sizes_and_same_batch_comparison_are_equal(self):
        one = gradient_alignment_diagnostics(self.model, self.batches, group_size=1, max_batches=None)
        two = gradient_alignment_diagnostics(self.model, self.batches, group_size=2, max_batches=None)
        self.assertEqual(one["modules"], two["modules"])
        compared = compare_lora_gradient_alignment(self.model, copy.deepcopy(self.model), self.batches,
                                                   ["first"], max_batches=1)
        self.assertEqual(compared["vanilla"], compared["tara"])

    def test_restores_mixed_flags_grad_objects_hooks_weights_and_eval_dropout(self):
        model = self.model.train()
        model.second.eval()
        model.embedding.weight.requires_grad_(False)
        for p in model.parameters():
            p.grad = torch.full_like(p, 3)
        states = {k: v.clone() for k, v in model.state_dict().items()}
        modes = {m: m.training for m in model.modules()}
        requires = {p: p.requires_grad for p in model.parameters()}
        grads = {p: p.grad for p in model.parameters()}
        hook = model.first.register_forward_hook(lambda *args: None)
        hooks = {m: (len(m._forward_hooks), len(m._forward_pre_hooks)) for m in model.modules()}
        calls = []

        def loss_fn(m, batch):
            self.assertTrue(all(not sub.training for sub in m.modules()))
            self.assertTrue(all(not p.requires_grad for p in m.parameters()))
            calls.append(True)
            return m(**batch).loss

        try:
            with torch.no_grad():
                gradient_alignment_diagnostics(model, self.batches, loss_fn=loss_fn)
            self.assertEqual(len(calls), 4)
            for p, flag in requires.items():
                self.assertEqual(p.requires_grad, flag)
                self.assertIs(p.grad, grads[p])
                torch.testing.assert_close(p.grad, torch.full_like(p, 3))
            for m, flag in modes.items():
                self.assertEqual(m.training, flag)
                self.assertEqual((len(m._forward_hooks), len(m._forward_pre_hooks)), hooks[m])
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, states[key], rtol=0, atol=0)
        finally:
            hook.remove()

    def test_zero_norm_cosine_is_explicit_null_and_not_in_quantiles(self):
        nn.init.zeros_(self.model.first.lora_A["default"].weight)
        nn.init.zeros_(self.model.first.lora_B["default"].weight)
        report = gradient_alignment_diagnostics(self.model, self.batches, ["first"])
        summary = report["summary"]
        self.assertEqual(summary["valid_cosines"], 0)
        self.assertEqual(summary["zero_norm_observations"], 1)
        self.assertEqual(report["observation_summary"]["zero_norm_observations"], 2)
        self.assertIsNone(report["modules"]["first"]["cosine_similarity"])
        self.assertIsNone(summary["mean"])
        self.assertIsNone(summary["median"])
        record = report["modules"]["first"]["observations"][0]
        self.assertIsNone(record["cosine_positive_gradient"])
        self.assertTrue(record["zero_effective_gradient"])
        self.assertFalse(record["zero_full_gradient"])
        json.dumps(report, allow_nan=False)

    def test_zero_full_gradient(self):
        report = gradient_alignment_diagnostics(self.model, self.batches, ["first"],
                    loss_fn=lambda m, batch: m(**batch).loss * 0)
        record = report["modules"]["first"]["observations"][0]
        self.assertTrue(record["zero_full_gradient"])
        self.assertTrue(record["zero_effective_gradient"])

    def test_failure_restores_state_and_removes_tensor_hooks(self):
        model = self.model.train()
        model.first.eval()
        modes = {m: m.training for m in model.modules()}
        requires = {p: p.requires_grad for p in model.parameters()}
        retained = []

        def failing(m, batch):
            out = m(**batch)
            retained.append(out.logits)
            raise RuntimeError("toy failure after forward")

        with self.assertRaisesRegex(RuntimeError, "toy failure"):
            gradient_alignment_diagnostics(model, self.batches, ["second"], loss_fn=failing)
        self.assertFalse(retained[0]._backward_hooks)
        for m, flag in modes.items():
            self.assertEqual(m.training, flag)
            self.assertEqual(len(m._forward_hooks), 0)
            self.assertEqual(len(m._forward_pre_hooks), 0)
        for p, flag in requires.items():
            self.assertEqual(p.requires_grad, flag)
            self.assertIsNone(p.grad)
        with self.assertRaisesRegex(ValueError, "Empty"):
            gradient_alignment_diagnostics(model, [], ["first"])

    def test_rejects_unsupported_and_bad_inputs_before_mutation(self):
        for kwargs in ({"group_size": 0}, {"max_batches": 0}, {"target_modules": []},
                       {"target_modules": ["missing"]}, {"target_modules": ["first", "first"]}):
            with self.assertRaises(ValueError):
                gradient_alignment_diagnostics(self.model, self.batches, **kwargs)
        with self.assertRaisesRegex(ValueError, "reiterable"):
            gradient_alignment_diagnostics(self.model, iter(self.batches))
        with torch.inference_mode(), self.assertRaisesRegex(ValueError, "inference_mode"):
            gradient_alignment_diagnostics(self.model, self.batches)
        self.model.first.merged = True
        with self.assertRaisesRegex(ValueError, "merged"):
            gradient_alignment_diagnostics(self.model, self.batches)
        self.assertTrue(self.model.training)

    def test_reused_target_accumulates_each_invocation(self):
        class Reused(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = ToyAdapter().double()

            def forward(self, x):
                return self.layer(x) + self.layer(x * 2)

        model = Reused().eval()
        batch = torch.randn(4, 3, dtype=torch.float64)
        loss_fn = lambda m, x: m(x).square().mean()
        loss = loss_fn(model, batch)
        a, b = model.layer.lora_A["default"].weight, model.layer.lora_B["default"].weight
        g, ga, gb = torch.autograd.grad(loss, (model.layer.base_layer.weight, a, b))
        d = effective_weight_direction(a, b, ga, gb, 1.7)
        expected = float(torch.nn.functional.cosine_similarity(g.flatten(), d.flatten(), dim=0))
        report = gradient_alignment_diagnostics(model, [batch], loss_fn=loss_fn)
        obs = report["modules"]["layer"]["observations"][0]
        self.assertAlmostEqual(obs["cosine_positive_gradient"], expected, places=12)
        self.assertEqual((obs["calls"], obs["rows"]), (2, 8))
        self.assertFalse(batch.requires_grad)

    def test_actual_peft_linear_forward_delta_weight_and_autograd(self):
        # Actual installed PEFT, constructed locally: no pretrained model or IO.
        from peft.tuners.lora.layer import Linear
        base = nn.Linear(3, 3, bias=False).double()
        module = Linear(base, "default", r=2, lora_alpha=5, lora_dropout=.6)
        module = module.double().eval()
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        with torch.no_grad():
            a.normal_()
            b.normal_()
        x = torch.randn(4, 3, dtype=torch.float64)
        scaling = module.scaling["default"]
        torch.testing.assert_close(module.get_delta_weight("default"), scaling * (b @ a))
        torch.testing.assert_close(module(x), x @ (base.weight + scaling * b @ a).T)
        loss = module(x).square().mean()
        g, ga, gb = torch.autograd.grad(loss, (base.weight, a, b))
        torch.testing.assert_close(ga, scaling * b.T @ g)
        torch.testing.assert_close(gb, scaling * g @ a.T)
        wrapper = nn.ModuleDict({"layer": module})
        report = gradient_alignment_diagnostics(wrapper, [x], ["layer"],
                    loss_fn=lambda m, batch: m["layer"](batch).square().mean())
        direction = effective_weight_direction(a, b, ga, gb, scaling)
        expected = float(torch.nn.functional.cosine_similarity(g.flatten(), direction.flatten(), dim=0))
        self.assertAlmostEqual(report["summary"]["mean"], expected, places=12)

if __name__ == "__main__":
    unittest.main()
