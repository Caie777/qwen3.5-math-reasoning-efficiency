import unittest

from scripts.analyze_thinking_v4 import events, at_positions, stable, policies


def event(pos, text, candidate=None, *, change=False, revision=False, checked=False):
    return dict(observed_token=pos, excerpt=text, line=pos, candidates=[] if candidate is None else [candidate],
                equations=[dict(arithmetic_valid=True, result=candidate)] if checked else [],
                candidate_changed=change, revision_cue=revision)


class ShadowTests(unittest.TestCase):
    def test_only_complete_lines_and_exact_equality(self):
        ev = events('Therefore 2 + 3 = 5\nWait, the answer is 6\nThe answer is 7')
        self.assertEqual([x['candidates'] for x in ev], [['5'], ['6']])
        self.assertTrue(ev[0]['equations'][0]['arithmetic_valid'])
        self.assertTrue(ev[1]['candidate_changed'])
        self.assertTrue(ev[1]['revision_cue'])
        self.assertFalse(events('Thus 2 + 3 = 6\n')[0]['equations'][0]['arithmetic_valid'])

    def test_event_token_is_newline_visible_not_first_numeric_mention(self):
        text = 'The answer is 25\nnext'
        ev = at_positions(events(text), lambda n: text[:n], len(text))
        self.assertEqual(ev[0]['observed_token'], text.index('\n')+1)

    def test_stability_window_and_fallback(self):
        ev = [event(320, 'Therefore 3 + 2 = 5', '5', checked=True), event(350, 'The answer is 5', '5')]
        self.assertIsNone(stable(ev, 383))
        self.assertEqual(policies([1] * 900, ev)['after_thinking_tokens'], 384)
        self.assertEqual(policies([1] * 900, [*ev, event(370, 'Wait', revision=True)])['reason'], 'fixed_fallback')
        self.assertEqual(policies([1] * 900, [ev[0], event(350, ev[0]['excerpt'], '5')])['reason'], 'fixed_fallback')
        self.assertEqual(policies([1] * 300, ev)['reason'], 'natural_or_short')
        self.assertEqual(policies([1] * 900, ev[1:])['after_thinking_tokens'], 768)

    def test_future_revision_does_not_change_past_trigger(self):
        ev = [event(320, 'Therefore 3 + 2 = 5', '5', checked=True), event(350, 'The answer is 5', '5')]
        future = event(500, 'Actually the answer is 7', '7', change=True, revision=True)
        self.assertEqual(stable(ev, 384), stable([*ev, future], 384))
