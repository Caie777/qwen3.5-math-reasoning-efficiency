import unittest

from scripts.intervene_thinking_v1 import CLOSE, EOS, OPEN, PREFIX, SUFFIX, TOTAL, continuation, prepare_prefix


class InterventionTests(unittest.TestCase):
    def test_single_close_charged_to_total_budget(self):
        ids = list(range(TOTAL))
        prefix = prepare_prefix(ids)
        self.assertEqual(prefix, ids[:PREFIX] + [CLOSE])
        self.assertEqual(SUFFIX, 255)
        self.assertEqual(len(prefix) + SUFFIX, TOTAL)
        context = [OPEN] + prefix
        suffix = [1] * (SUFFIX - 1) + [EOS]
        self.assertEqual(continuation(context + suffix, context), suffix)

    def test_refuse_archived_boundary_or_short_record(self):
        with self.assertRaises(ValueError):
            prepare_prefix([1] * (TOTAL - 1))
        for boundary in (OPEN, CLOSE, EOS):
            with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                prepare_prefix([1] * (TOTAL - 1) + [boundary])

    def test_reject_bad_output(self):
        for result in ([2, CLOSE, 4], [1, CLOSE], [1, CLOSE, EOS, 4], [1, CLOSE] + [2] * (SUFFIX + 1)):
            with self.subTest(length=len(result)), self.assertRaises(ValueError):
                continuation(result, [1, CLOSE])
