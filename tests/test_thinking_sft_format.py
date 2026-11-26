import json
import os
import unittest
from fractions import Fraction

from scripts import prepare_thinking_sft as fmt


class ArithmeticTests(unittest.TestCase):
    def test_exact_lexical_decimals(self):
        self.assertEqual(fmt.arithmetic('(0.10000000000000001 + .2)*3/2'),
                         Fraction('0.450000000000000015'))
        self.assertEqual(fmt.arithmetic('-(-5 + 2)'), 3)

    def test_unsafe_or_inexact_rejected(self):
        for source in ['f(1)', '2**3', '4//2', '1/0', '1e2', '1 < 2', '1_000']:
            with self.subTest(source=source), self.assertRaises(fmt.Rejected):
                fmt.arithmetic(source)
        for answer in ['Answer <<1/3=.33>>.33\n#### .33', 'Answer <<2+2=4>>5\n#### 4',
                       'Answer <<2+2=4>>4\n#### 5', 'Answer <<2+2=4>>4\n#### 4 trailing',
                       'Answer <<2+2=4>>4 <<malformed\n#### 4', 'Answer no calculator\n#### 4']:
            with self.subTest(answer=answer), self.assertRaises(fmt.Rejected):
                fmt.verified_answer(answer)

    def test_annotation_removal_and_numeric_format(self):
        self.assertEqual(fmt.verified_answer('Sum: 500+500=<<500+500=1000>>1,000.\n#### 1,000'),
                         ('Sum: 500+500=1,000.', '1000', 1))
        self.assertEqual(fmt.normalized_question(' Ｗhat\nIs  This? '), 'what is this?')


class FrozenTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get('THINKING_TEST_ARCHIVE') != '1':
            raise unittest.SkipTest('set THINKING_TEST_ARCHIVE=1 with the complete historical bundle')
        parquet, snapshot = fmt.default_assets(fmt.OLD)
        if not parquet.is_file() or not snapshot.is_dir():
            raise FileNotFoundError('archive tests require the local official parquet and snapshot')
        cls.tok = fmt.load_tokenizer(snapshot)
        cls.rows = fmt.source_rows(parquet)
        cls.blob = (fmt.OUTPUT / 'data.json').read_bytes()
        cls.data = json.loads(cls.blob)
        cls.audit = json.loads((fmt.OUTPUT / 'data_validation.json').read_bytes())

    def test_payload_source_counts_and_isolation(self):
        self.assertEqual(fmt.sha(self.blob), self.audit['data_sha256'])
        self.assertEqual({split: len(items) for split, items in self.data.items()}, fmt.SIZES)
        old_ids, _ = fmt.exclusions(fmt.ROOT, fmt.OLD, self.rows)
        questions = {fmt.normalized_question(self.rows[i]['question']) for i in old_ids}
        ids = set(old_ids)
        for split, entries in self.data.items():
            self.assertEqual([e['sample_id'] for e in entries], self.audit['ordered_ids'][split])
            for e in entries:
                idx = int(e['sample_id'])
                self.assertNotIn(idx, ids)
                ids.add(idx)
                self.assertEqual({key: e[key] for key in ('question', 'answer')}, self.rows[idx])
                key = fmt.normalized_question(e['question'])
                self.assertNotIn(key, questions)
                questions.add(key)
                if split != 'train':
                    self.assertEqual(set(e), {'sample_id', 'question', 'answer'})
                    text, prompt = fmt.prompt(self.tok, e['question'], split == 'dev_on')
                    self.assertEqual(prompt.count(fmt.CLOSE), int(split == 'dev_off'))
                    self.assertLessEqual(len(prompt), fmt.CAP)
                    self.assertEqual(text.endswith('<think>\n'), split == 'dev_on')

    def test_every_training_prefix_mask_close_final_and_eos(self):
        for e in self.data['train']:
            with self.subTest(sample=e['sample_id']):
                rationale, final, count = fmt.verified_answer(e['answer'])
                self.assertEqual((e['rationale'], e['final']), (rationale, final))
                self.assertGreater(count, 0)
                _, prefix = fmt.prompt(self.tok, e['question'], True)
                ids, labels = e['input_ids'], e['labels']
                start = len(prefix)
                self.assertEqual(ids[:start], prefix)
                self.assertLessEqual(len(ids), fmt.CAP)
                self.assertEqual(e['attention_mask'], [1] * len(ids))
                self.assertNotIn(fmt.PAD, ids)
                self.assertEqual(ids.count(fmt.CLOSE), 1)
                close, stop = ids.index(fmt.CLOSE), ids.index(fmt.EOS, start)
                self.assertTrue(start < close < stop < len(ids))
                self.assertEqual(labels[:start], [fmt.IGNORE] * start)
                self.assertEqual(labels[start:stop + 1], ids[start:stop + 1])
                self.assertEqual(labels[stop + 1:], [fmt.IGNORE] * (len(ids) - stop - 1))
                self.assertEqual(self.tok.decode(ids[start:stop + 1], skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False),
                                 f'{rationale}\n</think>\n\n#### {final}<|im_end|>')

    def test_reference_dynamic_padding_is_not_supervised(self):
        original = self.data['train']
        padded = fmt.padded_batch(original)
        width = max(len(e['input_ids']) for e in original)
        self.assertGreater(width, min(len(e['input_ids']) for e in original))
        for before, after in zip(original, padded, strict=True):
            length = len(before['input_ids'])
            self.assertEqual(len(after['input_ids']), width)
            for key, fill in [('input_ids', fmt.PAD), ('labels', fmt.IGNORE), ('attention_mask', 0)]:
                self.assertEqual(after[key][:length], before[key])
                self.assertEqual(after[key][length:], [fill] * (width - length))
