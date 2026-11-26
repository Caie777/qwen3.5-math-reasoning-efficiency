"""Synthetic archived scoring only; no tokenizer or model imports."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import report_weight_edit_v2 as r


def store(path, value):
    path.write_text(json.dumps(value),encoding='utf-8')


def commit(directory, i, arm, row):
    row['arm_sha256']=r.digest({k:v for k,v in row.items() if k!='arm_sha256'})
    store(directory/f'{i:03d}-{arm}.json',row)
    return r.digest(row)


def build(root):
    f={'on':[dict(sample_id='10',gt='7'),dict(sample_id='20',gt='7')],
       'off':[dict(sample_id='30',gt='7'),dict(sample_id='40',gt='7')]}
    frozen=root/'frozen.json';store(frozen,f)
    cfg=dict(prefix_equivalence='trajectory_only',frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
    store(root/'configuration.json',cfg); rid=r.digest(cfg)
    for mode,cap in r.CAPS.items():
        directory=root/mode/'records';directory.mkdir(parents=True)
        store(directory.parent/'runtime.json',dict(status='complete',mode=mode,cap=cap,run_id=rid,paired_questions=2))
        for i,s in enumerate(f[mode]):
            digests={}
            for arm in r.ARMS:
                if mode=='on':
                    n=2500 if arm=='base' else 1024; pos=1800 if arm=='base' else 400
                    eos=i==0; n=n if eos else cap
                    ids=[1]*(pos-1)+[r.CLOSE]+[1]*(n-pos-int(eos))+([r.EOS] if eos else [])
                else:
                    n=cap if arm=='base' else 4;pos=None;eos=True
                    ids=[1]*(n-1)+[r.EOS]
                correct=i==0
                pred='7' if correct else ('8' if eos else None)
                metric=dict(close_positions=[pos] if pos else [],forced_close=False,autonomous_close_position=pos,
                            explicit_prediction=pred,primary=correct and eos,explicit_correct=correct,
                            correct_without_eos=correct and not eos,natural_eos=eos,early_wrong=bool(pos and pos<=768 and not correct))
                if i==0:
                    metric.update(numeric_alignment_status='measured',first_correct_numeric_is_proxy=True,
                                  first_correct_numeric_token=2,explicit_numeric_token=n-1,correct_to_submission_tokens=n-3)
                elif arm=='base':
                    metric.update(numeric_alignment_status='unaligned',first_correct_numeric_is_proxy=True,
                                  first_correct_numeric_token=None,explicit_numeric_token=None,correct_to_submission_tokens=None)
                result=dict(raw_generated_ids=ids,generated_tokens=n,limit_hit=n==cap,max_new_tokens=cap,
                            observed_close_boundary=pos is not None,thinking_ended=pos is not None,entered_thinking=mode=='on',
                            eos_terminated=eos,stop_reason='eos' if eos else 'max_new_tokens',parse_error=False,
                            final_answer_produced=True,thinking_tokens=pos-1 if pos else 0,final_tokens=n-(pos or 0)-int(eos),
                            repetition={'suspected_repetition':mode=='on','repeated_8gram_ratio':.9})
                row=dict(mode=mode,cap=cap,index=i,arm=arm,run_id=rid,sample=s,result=result,metrics=metric,error=None,
                         seconds=1.,end_to_end_seconds=2.,tokens_per_second=10.,memory={'sampled_peak_rss_bytes':31},prompt_ids_sha256='same')
                if mode=='off' and i==1 and arm=='clc':row.update(error={'kind':'timeout'},result=None,metrics=None,prompt_ids_sha256=None)
                digests[arm]=commit(directory,i,arm,row)
            store(directory/f'{i:03d}-pair.json',dict(index=i,mode=mode,cap=cap,sample_id=s['sample_id'],run_id=rid,arms=digests))


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name);build(self.root)

    def modify(self,mode,i,arm,edit):
        directory=self.root/mode/'records'; row=r.read(directory/f'{i:03d}-{arm}.json');edit(row)
        path=directory/f'{i:03d}-pair.json'; receipt=r.read(path);receipt['arms'][arm]=commit(directory,i,arm,row);store(path,receipt)

    def test_trajectory_only_off_eos_at_cap_and_proxy(self):
        doc=r.collect(self.root);on,off=(doc['modes'][m] for m in ('on','off'))
        self.assertEqual(on['trajectory']['1024']['clc']['strict_success_eos_by_cut'],1)
        self.assertEqual(on['trajectory']['1024']['base']['strict_success_eos_by_cut'],0)
        self.assertEqual(on['trajectory']['2048']['base']['valid_close_in_full_layout_by_cut'],2)
        self.assertEqual(on['trajectory']['3072']['base']['strict_success_eos_by_cut'],1)
        self.assertEqual(on['trajectory']['1024']['clc']['no_eos_reaching_cut'],1)
        self.assertIsNone(off['trajectory']);self.assertIsNone(off['pairs'][0]['base']['valid_close'])
        self.assertTrue(off['pairs'][0]['base']['primary']);self.assertTrue(off['pairs'][0]['base']['limit_hit'])
        self.assertEqual(off['paired_all']['explicit_wrong_with_eos']['base_only'],1)
        self.assertEqual(off['paired_both_scored']['primary']['n'],1)
        self.assertEqual(on['arms']['base']['numeric']['alignment_counts'],{'measured':1,'unaligned':1})
        self.assertEqual(on['arms']['clc']['numeric']['alignment_counts'],{'measured':1,'unmeasured':1})
        self.assertIn('不是独立预算实验',r.markdown(doc))

    def test_fail_closed_for_bad_alignment_and_unpaired_prompt(self):
        self.modify('on',0,'base',lambda x:x['metrics'].update(correct_to_submission_tokens=8))
        with self.assertRaisesRegex(ValueError,'distance'):r.collect(self.root,'on')
        self.modify('on',0,'base',lambda x:x['metrics'].update(correct_to_submission_tokens=2497))
        self.modify('on',0,'base',lambda x:x.update(prompt_ids_sha256='other'))
        with self.assertRaisesRegex(ValueError,'mismatched paired prompt'):r.collect(self.root,'on')

    def test_without_global_marker_single_mode_and_exclusive_idempotence(self):
        (self.root/'off/runtime.json').unlink()
        self.assertEqual(list(r.collect(self.root,'on')['modes']),['on'])
        with self.assertRaises(OSError):r.collect(self.root)
        outputs=[('paired_results.json','{}\n'),('SUMMARY.md','x\n')]
        self.assertEqual(r.publish_idempotent(self.root,outputs),2)
        self.assertEqual(r.publish_idempotent(self.root,outputs),0)
        with self.assertRaisesRegex(ValueError,'mismatched report'):
            r.publish_idempotent(self.root,[('paired_results.json','new')])


if __name__=='__main__':
    unittest.main()
