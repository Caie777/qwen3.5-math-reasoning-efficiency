import json
from types import SimpleNamespace

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch

from scripts import lswe_v2_prefix as prefix
from scripts import lswe_v2_prefix_formal as formal


def test_fence_disables_frozen_forwards_but_keeps_edit_gradient():
    class Layer(torch.nn.Module):
        def __init__(self, gradient_checkpointing):
            super().__init__()
            self.gradient_checkpointing = gradient_checkpointing

        def forward(self, hidden_states):
            return hidden_states + 1

    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(3, 5).requires_grad_(False)
    model.body = torch.nn.Module()
    model.body.layers = torch.nn.ModuleList(Layer(True) for _ in range(24))
    model.theta = torch.nn.Parameter(torch.zeros(8))
    layer15 = model.body.layers[15]
    layer15.register_forward_hook(lambda _m, _a, out: out + model.theta.sum())
    handle = model.embedding.register_forward_hook(lambda _m, _a, out: out.requires_grad_(True))
    model.disable_input_require_grads = handle.remove
    inside = {}
    prefix.fence(model, model.body, model.embedding, torch, inside.__setitem__)
    h = model.embedding(torch.tensor([1, 2]))
    for i, layer in enumerate(model.body.layers):
        h = layer(hidden_states=h)
        assert layer.gradient_checkpointing == (i >= 15)
        assert h.requires_grad == (i >= 15)
    assert inside == dict.fromkeys(['embedding', *range(15)], False)
    h.sum().backward()
    assert torch.equal(model.theta.grad, torch.full((8,), 10.0))


def test_storage_only_packs_exact_frozen_values():
    layer = torch.nn.Linear(512, 512, bias=True).requires_grad_(False)
    layer.weight.data = layer.weight.bfloat16().float()
    edited = torch.nn.Linear(512, 512, bias=False).requires_grad_(False)
    edited.weight.data = edited.weight.bfloat16().float()
    not_exact = torch.nn.Linear(512, 512, bias=False).requires_grad_(False)
    with torch.no_grad():
        not_exact.weight[0, 0] = 1.0001
    embedding = torch.nn.Embedding(10, 512)
    body = SimpleNamespace(layers=torch.nn.ModuleList([layer, edited, not_exact]))
    edit = SimpleNamespace(t=torch, e=SimpleNamespace(model=SimpleNamespace(get_input_embeddings=lambda: embedding)),
                           body=body, head=embedding, parts=[{'weight': edited.weight}])
    x = torch.linspace(-1, 1, 512).requires_grad_(True)
    before = layer(x);before.sum().backward();g = x.grad.clone();x.grad = None
    audit = prefix.bound_workspaces(edit)
    assert audit['packed_storage_savings_bytes'] == 512 * 512 * 2
    assert layer.weight.dtype == torch.bfloat16
    assert edited.weight.dtype == not_exact.weight.dtype == torch.float32
    after = layer(x);after.sum().backward()
    assert torch.equal(before, after)
    assert torch.equal(g, x.grad)


def test_formal_admission_refuses_incomplete_outcome():
    with TemporaryDirectory() as tmp, patch.object(prefix, 'ROOT', Path(tmp)), patch.object(formal, 'ROOT', Path(tmp) / 'formal'):
        cfg = {'beta': 0.1}
        run_id = formal.io.digest(cfg)
        (prefix.ROOT / 'configuration.json').write_text(json.dumps(cfg))
        (prefix.ROOT / 'outcome.json').write_text(json.dumps({'run_id': run_id, 'stages': {'short': 'passed'}}))
        with unittest.TestCase().assertRaisesRegex(ValueError, 'Incomplete or stale'):
            formal.admit({'prefix_preflight': run_id})
        assert not formal.ROOT.exists()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for f in (
        test_fence_disables_frozen_forwards_but_keeps_edit_gradient,
        test_storage_only_packs_exact_frozen_values,
        test_formal_admission_refuses_incomplete_outcome,
    ))
