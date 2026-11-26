"""Synthetic archive only: no model/tokenizer imports or real evaluation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import report_thinking_v4 as v4


def save(path, x):
    path.write_text(json.dumps(x, ensure_ascii=False), encoding='utf-8')


def build(root):
    records = root/'records'; records.mkdir()
    sessions = root/'sessions'; sessions.mkdir()
    cfg = dict(cuts=v4.CUTS, cap=1024, close_id=v4.CLOSE, eos_id=v4.EOS,
               method={a:a for a in v4.ARMS}, sample_ids=list(range(128)))
    run_id = v4.digest(cfg)
    save(root/'configuration.json',cfg)
    save(root/'smoke.json',dict(passed=True,run_id=run_id,sample_ids=[0,1]))
    save(sessions/'a.json',dict(wall_seconds=10.))
    save(sessions/'b.json',dict(wall_seconds=9.))
    save(root/'runtime.json',dict(paired_questions=128,sessions=['a.json','b.json'],cumulative_session_wall_seconds=19.))
    for i in range(128):
        arms = {}
        for arm in v4.ARMS:
            cut = v4.CUTS.get(arm)
            pos = {0:30, 1:700, 2:801}.get(i)
            reused = bool(cut and pos and pos <= cut)
            forced = bool(cut and not reused)
            correct = i in (0,1) or (i==2 and arm!='B') or i==3 and arm=='C'
            wrong = i==2 and arm=='B'
            eos = correct or wrong
            c = (cut+1 if forced else pos)
            ids = [1]*1024 if c is None else [1]*(c-1)+[v4.CLOSE]+([2,v4.EOS] if eos else [1]*(1024-c))
            own = c if not forced else None
            m = dict(explicit_correct=correct, primary=correct and eos, natural_eos=eos,
                     correct_without_eos=correct and not eos, early_wrong=bool(own and own<=768 and not correct),
                     autonomous_close_position=own, explicit_prediction='42' if correct else ('4' if wrong else None),
                     forced_close=forced, close_positions=[c] if c else [])
            result = dict(raw_generated_ids=ids,generated_tokens=len(ids),limit_hit=len(ids)==1024,
                          observed_close_boundary=bool(c),eos_terminated=eos,stop_reason='eos' if eos else 'max_new_tokens',
                          thinking_ended=bool(c),final_answer_produced=bool(c),parse_error=False,
                          thinking_tokens=c-1 if c else len(ids),final_tokens=len(ids)-(c or len(ids))-int(eos),
                          final_text='#### 42' if correct else ('#### 4' if wrong else ('other text' if c else '')),
                          thinking_text='Reason')
            kv = None
            if i<2 and cut:
                kv = {'mode':'inherited_no_new_call'} if reused else dict(mode='split_at_close_vs_full_prefill',
                     pre_close_matches_A_next=True,cut=cut,cache_length=10+cut+1,first_final_id=ids[cut+1],max_abs_logit_delta=.005)
            seconds = 0. if reused else 2. if forced else 9.
            row = dict(index=i,arm=arm,run_id=run_id,sample=dict(sample_id=i,gt='42'),prompt_ids_sha256='same',prompt_tokens=10,
                       error=None,result=result,metrics=m,kv_check=kv,reused_full_A=reused,
                       prefix_reused_tokens=cut if forced else 0,actual_new_decodes=0 if reused else len(ids)-(cut+1 if forced else 0),
                       seconds=seconds,memory=None if reused else {'sampled_peak_rss_bytes':1000},
                       paired_workflow_seconds=9.+seconds if cut else None, prefix_768_seconds=5. if arm=='A' and len(ids)>=768 else None,
                       thinking_gold_numeric_position=640 if arm=='A' and i==1 else (641 if arm=='A' and i==2 else None))
            if i == 4 and arm == 'C':
                row.update(error={'kind':'wall_timeout'},result=None,metrics=None)
            row['arm_sha256'] = v4.digest(row)
            save(records/f'{i:03d}-{arm}.json',row)
            arms[arm] = v4.digest(row)
        save(records/f'{i:03d}-pair.json',dict(index=i,sample_id=i,arms=arms))


class ReportV4(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory(); self.addCleanup(td.cleanup); self.root=Path(td.name)
        build(self.root)

    def reseal(self, i, arm, edit):
        path=self.root/'records'/f'{i:03d}-{arm}.json'; r=v4.read(path); edit(r)
        r['arm_sha256']=v4.digest({k:v for k,v in r.items() if k!='arm_sha256'}); save(path,r)
        p=self.root/'records'/f'{i:03d}-pair.json'; marker=v4.read(p); marker['arms'][arm]=v4.digest(r); save(p,marker)

    def test_full_report_including_threshold_and_wrong(self):
        result=v4.collect(self.root); comps=result['paired_all']; self.assertEqual(comps['C_minus_B']['n'],128)
        self.assertEqual(comps['C_minus_B']['treatment_only'],2)
        self.assertEqual(comps['B_minus_A']['baseline_only'],1)
        self.assertEqual(result['paired_all_three_scored']['C_minus_B']['n'],127)
        self.assertEqual(result['arms']['B']['explicit_wrong_with_eos'],1)
        self.assertEqual(result['arms']['B']['reused_full_A'],2)
        self.assertEqual(result['arms']['C']['reused_full_A'],1)
        self.assertEqual(result['arms']['C']['seconds']['measured_call_excluding_full_A_reuse']['n'],126)
        gates=result['A_prefix_proxy_strata']; k='thinking_gold_numeric_position'
        self.assertEqual(gates['640'][k]['by_cut_inclusive']['n'],1)
        self.assertEqual(gates['768'][k]['by_cut_inclusive']['n'],2)
        self.assertIn('不能把表中差异当成在线端到端提速',v4.markdown(result))

    def test_reject_resealed_prefix_and_smoke_inconsistency(self):
        self.reseal(1,'C',lambda r:r['kv_check'].update(first_final_id=99))
        with self.assertRaisesRegex(ValueError,'smoke KV'):
            v4.collect(self.root)
        self.reseal(1,'C',lambda r:r['kv_check'].update(first_final_id=2))
        self.reseal(2,'C',lambda r:r['result']['raw_generated_ids'].__setitem__(639,9))
        with self.assertRaisesRegex(ValueError,'prefix/cut'):
            v4.collect(self.root)

    def test_read_only_annotations_exact_line_and_no_rescore(self):
        note=self.root/'input.json'; a={'index':2,'arm':'B','body':'correct','format':'compliant',
                                     'evidence':[{'line_1based':1,'excerpt':'#### 4'}]}
        save(note,{'records':[a]}); report=v4.collect(self.root,note)
        b=report['pairs'][2]['B']; self.assertTrue(b['explicit_wrong']); self.assertFalse(b['primary'])
        self.assertEqual(b['human_review']['body'],'correct')
        a['evidence'][0]['excerpt']='wrong'; save(note,{'records':[a]})
        with self.assertRaisesRegex(ValueError,'does not match'):
            v4.collect(self.root,note)

    def test_bootstrap_pairs_reproducible_and_degenerate(self):
        rows=[{arm:{'primary':arm=='B','failed':False} for arm in v4.ARMS} for _ in range(4)]
        a=v4.contrasts(rows,draws=99)
        self.assertEqual(a,v4.contrasts(rows,draws=99))
        self.assertEqual(a['B_minus_A']['ci95_percentage_points'],[100,100])
        self.assertEqual(a['C_minus_B']['ci95_percentage_points'],[-100,-100])
        self.assertIsNone(v4.contrasts([],draws=99)['C_minus_A']['ci95_percentage_points'])


if __name__=='__main__':
    unittest.main()
