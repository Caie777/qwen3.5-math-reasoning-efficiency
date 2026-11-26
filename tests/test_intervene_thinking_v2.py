import unittest
from types import SimpleNamespace

from scripts.intervene_thinking_v2 import CloseBias, START, gate, hard_condition, score_record
from scripts.intervene_thinking_v1 import CLOSE, EOS


class V2Tests(unittest.TestCase):
    def test_bias_applies_at_640_to_close_only_then_disables(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest('PyTorch not installed; CPU tensor test only')
        p = CloseBias(2)
        scores = torch.zeros(1, CLOSE + 1)
        scores[0, EOS] = 1
        # A close in the prompt is not a generated close.
        def ids(n, last=0):
            return torch.tensor([[CLOSE, 0] + [0] * (n - 1) + [last]])
        self.assertIs(p(ids(START - 2), scores), scores)
        result = p(ids(START - 1), scores)
        self.assertEqual(result[0, CLOSE].item(), 2.)
        self.assertEqual(result[0, EOS].item(), 1.)
        self.assertEqual(scores[0, CLOSE].item(), 0.)
        self.assertEqual(torch.count_nonzero(result - scores).item(), 1)
        self.assertEqual(p.applied[0]['position'], 640)
        self.assertIs(p(ids(START, CLOSE), scores), scores)
        self.assertIs(p(ids(START + 1), scores), scores)
        self.assertEqual(len(p.applied), 1)

    def test_hard_close_only_if_no_prior_close_or_stop(self):
        self.assertEqual(hard_condition([1] * 1024), [1] * 768 + [CLOSE])
        self.assertIsNone(hard_condition([1] * 767 + [CLOSE] + [1] * 256))
        self.assertEqual(hard_condition([1] * 768 + [CLOSE]), [1] * 768 + [CLOSE])
        self.assertIsNone(hard_condition([1, EOS]))

    def test_explicit_primary_and_forced_close_distinction(self):
        extractor = SimpleNamespace(normalize_number=lambda x: x)
        r = dict(raw_generated_ids=[1] * 768 + [CLOSE, 1, EOS], final_text='#### 12',
                 stop_reason='eos', eos_terminated=True)
        scored = score_record(r, '12', extractor, True)
        self.assertTrue(scored['primary'])
        self.assertIsNone(scored['autonomous_close_position'])
        for text in ('the result is 12', '#### 99\n#### 12', 'say #### 12 inline', '#### 12 cats'):
            self.assertFalse(score_record({**r, 'final_text': text}, '12', extractor, True)['primary'])
        self.assertTrue(score_record({**r, 'stop_reason': 'max_new_tokens'}, '12', extractor, True)['correct_without_eos'])

    def test_gate_requires_primary_gain_without_more_early_failures(self):
        def row(p, e=False):
            return {'metrics': {'primary': p, 'early_wrong': e}}
        self.assertFalse(gate([{'A': row(False), 'C': row(False)}])['continue'])
        self.assertTrue(gate([{'A': row(False), 'C': row(True)}])['continue'])
        self.assertFalse(gate([{'A': row(False), 'C': row(True)}, {'A': row(False), 'C': row(False, True)}])['continue'])
