"""V5 report and gate tests with synthetic artifacts only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import report_thinking_v5 as v5


def write(path,obj):
    path.write_text(json.dumps(obj),encoding='utf-8')


def seal(rec, row):
    row['arm_sha256'] = v5.digest({k:v for k,v in row.items() if k!='arm_sha256'})
    write(rec/f'{row["index"]:03d}-{row["arm"]}.json',row)
    return v5.digest(row)


def fixture(root,n=16):
    root.mkdir(exist_ok=True); rec=root/'records'; rec.mkdir(); sess=root/'sessions'; sess.mkdir()
    cfg=dict(stage=n,cap=1024,thinking_cap=768,close_id=v5.CLOSE,eos_id=v5.EOS,format_text='#### ',format_ids=[81,82],sample_ids=list(range(n)))
    run=v5.digest(cfg); write(root/'configuration.json',cfg)
    write(root/'smoke.json',dict(passed=True,run_id=run,sample_ids=[0,1]))
    write(sess/'one.json',dict(wall_seconds=10.))
    write(root/'runtime.json',dict(paired_questions=n,sessions=['one.json'],cumulative_session_wall_seconds=10.))
    for i in range(n):
        base=dict(index=i,sample=dict(sample_id=i,gt='42'),run_id=run,prompt_ids_sha256='same',error=None)
        inherit=i==1
        forced=i>=2
        ids=[4]*768 if forced else [4, v5.EOS if inherit else v5.CLOSE]
        stop='thinking_cap' if forced else ('eos' if inherit else 'natural_close')
        marks={'P':seal(rec,dict(**base,arm='P',ids=ids,stopped=stop,forced_close=forced,seconds=4.))}
        for a in 'BC':
            injected=cfg['format_ids'] if a=='C' and not inherit else []
            prefix=ids+([v5.CLOSE] if forced else [])+injected
            gold=(i==0 and a=='C') or i==2
            wrong=(i==0 and a=='B') or (i==3 and a=='C')
            pred='42' if gold else '1' if wrong else None
            suffix=[] if inherit else ([7,v5.EOS] if pred else [8]*(1024-len(prefix)))
            all_ids=prefix+suffix
            eos=all_ids[-1]==v5.EOS
            close=[] if inherit else [769 if forced else 2]
            sec=0. if inherit else (1. if a=='C' else 2.)
            result=dict(raw_generated_ids=all_ids,eos_terminated=eos,stop_reason='eos' if eos else 'max_new_tokens',
                        generated_tokens=len(all_ids),limit_hit=len(all_ids)==1024,observed_close_boundary=bool(close),
                        thinking_ended=bool(close),final_answer_produced=bool(close),parse_error=False,
                        thinking_tokens=len(ids)-int(not forced),final_tokens=len(suffix)+len(injected)-int(eos and not inherit))
            metrics=dict(primary=gold and eos,explicit_correct=gold,explicit_wrong_with_eos=wrong and eos,
                         natural_eos=eos,correct_without_eos=gold and not eos,forced_close=forced,injected_format=bool(injected),
                         early_wrong=not forced and bool(close) and not gold,autonomous_close_position=close[0] if close and not forced else None,
                         autonomous_format=a=='B' and pred is not None, explicit_prediction=pred,close_positions=close)
            row=dict(**base,arm=a,result=result,metrics=metrics,seconds=sec,branch_prefix=prefix,
                     injected_format_ids=injected,actual_new_decodes=len(suffix),full_pipeline_seconds=sec+4.)
            marks[a]=seal(rec,row)
        write(rec/f'{i:03d}-pair.json',dict(index=i,sample_id=i,arms=marks))


class ReportTests(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory();self.addCleanup(td.cleanup);self.base=Path(td.name);self.root=self.base/'stage16';fixture(self.root)

    def reseal(self,i,arm,edit):
        rec=self.root/'records'; row=v5.read(rec/f'{i:03d}-{arm}.json');edit(row); h=seal(rec,row)
        path=rec/f'{i:03d}-pair.json'; mark=v5.read(path);mark['arms'][arm]=h;write(path,mark)

    def test_report_gate_inherit_and_safety(self):
        r=v5.collect(self.root,16);g=r['gate']
        self.assertTrue(g['advance']);self.assertEqual(g['primary_gain'],1);self.assertEqual(g['wrong_eos_gain'],0)
        self.assertEqual(r['arms']['C']['injected_format'],15)
        self.assertEqual(r['arms']['C']['branch_call_seconds']['n'],15)
        self.assertEqual(r['pairs'][1]['C']['common_eos_no_branch'],True)
        self.assertEqual(r['pairs'][0]['C']['close_positions'],[2])
        self.assertEqual(r['pairs'][2]['C']['close_positions'],[769])
        self.assertEqual(r['safety']['counts']['B_wrong_EOS_to_C_primary'],1)
        self.assertEqual(r['safety']['counts']['new_C_wrong_EOS_with_shorter_branch_call_than_B'],1)
        self.assertIn('在线端到端',v5.markdown(r))

    def test_execution_error_blocks_otherwise_valid_gate(self):
        self.reseal(15,'C',lambda a:a.update(error={'kind':'wall_timeout'},result=None,metrics=None))
        g=v5.collect(self.root,16)['gate'];self.assertFalse(g['advance']);self.assertEqual(g['execution_errors'],1);self.assertEqual(g['primary_gain'],1)

    def test_gate_thresholds(self):
        p=[{a:{'error':None, 'primary':False, 'explicit_wrong_with_eos':False} for a in 'PBC'} for _ in range(16)]
        self.assertFalse(v5.gate_for(p,'fake')['advance'])
        p[2]['C']['primary']=True; p[3]['C']['explicit_wrong_with_eos']=True
        self.assertTrue(v5.gate_for(p,'fake')['advance'])
        p[4]['C']['explicit_wrong_with_eos']=True
        self.assertFalse(v5.gate_for(p,'fake')['advance'])
        p[5]['B']['explicit_wrong_with_eos']=True
        self.assertTrue(v5.gate_for(p,'fake')['advance'])

    def test_reject_double_close_or_bad_prefix_even_when_resealed(self):
        self.reseal(0,'C',lambda a:a['branch_prefix'].insert(2,v5.CLOSE))
        with self.assertRaisesRegex(ValueError,'wrong branch prefix'):
            v5.collect(self.root,16)

    def test_stage64_has_no_gate(self):
        dest=self.base/'stage64';fixture(dest,64); result=v5.collect(dest,64)
        self.assertIsNone(result['gate']);self.assertEqual(result['paired_primary']['n'],64)


if __name__=='__main__':
    unittest.main()
