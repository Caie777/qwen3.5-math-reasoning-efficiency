"""Stdlib-only synthetic archive; never imports the V3 runner or models."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

spec = importlib.util.spec_from_file_location('report_v3', Path(__file__).resolve().parents[1] / 'scripts/report_thinking_v3.py')
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


def store(path, obj):
    path.write_text(v3.canonical(obj)+'\n', encoding='utf-8')


def build(root):
    rd = root / 'records'; rd.mkdir()
    sd = root / 'sessions'; sd.mkdir()
    cfg = {'sample_ids': [str(i) for i in range(128)], 'cap': 1024, 'close_id': v3.CLOSE, 'eos_id': v3.EOS}
    store(root/'configuration.json', cfg)
    store(sd/'first.json', {'wall_seconds': 10., 'paired_questions': 2})
    store(sd/'last.json', {'wall_seconds': 20., 'paired_questions': 128})
    store(root/'runtime.json', {'paired_questions': 128, 'sessions': ['first.json', 'last.json'], 'cumulative_session_wall_seconds': 30.})
    for i in range(128):
        arms = {}
        for arm in 'AB':
            row = dict(index=i, arm=arm, sample=dict(sample_id=str(i), gt='42'), run_id=v3.digest(cfg),
                       prompt_ids_sha256='same', error=None, metrics=None, result=None, seconds=0., memory=None)
            if i == 125 or i == 126 and arm == 'B':
                row['error'] = {'kind': 'blocked_by_A' if i == 125 and arm == 'B' else 'timeout'}
            else:
                reuse = i == 0 and arm == 'B'
                forced = i > 0 and arm == 'B'
                correct = i in (0,126) or i < 17 and forced
                if i == 0:
                    ids = [1]*30 + [v3.CLOSE,2,v3.EOS]; eos=True
                elif forced:
                    ids = [1]*768 + [v3.CLOSE,2,v3.EOS]; eos=True
                elif correct:
                    ids = [1]*800 + [v3.CLOSE,2,v3.EOS]; eos=True
                else:
                    ids = [1]*1024; eos=False
                close = [j for j,t in enumerate(ids,1) if t == v3.CLOSE]
                own = close[0] if close and not forced else None
                pred = '42' if correct else ('14' if forced else None)
                row.update(seconds=0. if reuse else (2. if forced else 8.),
                           memory=None if reuse else {'sampled_peak_rss_bytes': 1024},
                           prefix_768_seconds=5. if arm=='A' and i>0 else None,
                           paired_workflow_seconds=8. if reuse else (10. if forced else None),
                           reconstructed_online_seconds=7. if forced else None,
                           reused_full_A=reuse, prefix_reused_tokens=768 if forced else 0,
                           actual_new_decodes=0 if reuse else len(ids)-(769 if forced else 0),
                           thinking_gold_numeric_position=768 if i == 1 else (769 if i == 2 and arm == 'A' else None),
                           thinking_gold_marker_position=768 if i == 1 else None,
                           result=dict(raw_generated_ids=ids, generated_tokens=len(ids), limit_hit=len(ids)==1024,
                                       observed_close_boundary=bool(close), thinking_ended=bool(close), final_answer_produced=bool(close),
                                       parse_error=False, stop_reason='eos' if eos else 'max_new_tokens', eos_terminated=eos,
                                       thinking_tokens=close[0]-1 if close else len(ids), final_tokens=int(bool(close))),
                           metrics=dict(close_positions=close, forced_close=forced, explicit_prediction=pred,
                                        autonomous_close_position=own, explicit_correct=correct, primary=correct and eos,
                                        natural_eos=eos, correct_without_eos=False, early_wrong=False))
            row['arm_sha256'] = v3.digest(row)
            arms[arm] = v3.digest(row)
            store(rd/f'{i:03d}-{arm}.json', row)
        store(rd/f'{i:03d}-pair.json', dict(index=i, sample_id=str(i), arms=arms))


class ReportTest(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory(); self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        build(self.root)

    def test_128_pair_metrics_failed_vs_wrong_and_proxy_boundary(self):
        r=v3.collect(self.root); p=r['paired_all']; s=r['A_prefix_proxy_strata']
        self.assertEqual((p['n'],p['both_success'],p['B_only_improvements'],p['A_only_regressions']), (128,1,16,1))
        self.assertEqual(r['paired_both_scored']['n'], 126)
        self.assertEqual(r['arms']['A']['failed'], 1)
        self.assertEqual(r['arms']['B']['failed'], 2)
        self.assertEqual(r['arms']['B']['seconds']['decode_call_excluding_full_reuse']['n'],125)
        for field in v3.PROXIES:
            self.assertEqual(s[field]['by_768_inclusive']['n'],1)
            self.assertEqual(s[field]['A_record_unavailable'],1)
        text=v3.report_md(r)
        self.assertIn('不是实测在线', text)
        self.assertIn('128', text)

    def test_pair_tampering_detected(self):
        p=self.root/'records/000-B.json'
        row=v3.read(p); row['seconds']=999; store(p,row)
        with self.assertRaisesRegex(ValueError,'digest'):
            v3.collect(self.root)

    def test_refuse_uncommitted_and_noncumulative_runtime(self):
        rt=self.root/'runtime.json'; orig=v3.read(rt); corrupt={**orig,'cumulative_session_wall_seconds':99}
        store(rt,corrupt)
        with self.assertRaisesRegex(ValueError,'timings'):
            v3.collect(self.root)
        store(rt,orig)
        (self.root/'records/127-pair.json').unlink()
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            v3.collect(self.root)

    def test_publish_no_overwrite(self):
        v3.publish_many(self.root,[('paired_results.json','{}'),('SUMMARY.md','ok')])
        with self.assertRaisesRegex(ValueError,'overwrite'):
            v3.publish_many(self.root,[('paired_results.json','bad'),('SUMMARY.md','bad')])
        self.assertEqual((self.root/'SUMMARY.md').read_text(),'ok')


if __name__=='__main__':
    unittest.main()
