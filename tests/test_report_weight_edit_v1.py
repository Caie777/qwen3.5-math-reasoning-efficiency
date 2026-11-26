"""Synthetic archives only; no inference runtime, model imports, or network."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import report_weight_edit_v1 as rep


def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False), encoding='utf-8')


def seal(path,row):
    row['arm_sha256']=rep.digest({k:v for k,v in row.items() if k!='arm_sha256'})
    save(path,row)
    return rep.digest(row)


def make(root, audited=False):
    common=lambda si:dict(sample_id=str(si),question=f'Question {si}',gt='7')
    frozen={'samples':[common(i) for i in range(3)],'samples_4096':[common(2),common(0)]}
    f=root/('frozen_audited.json' if audited else 'frozen.json'); save(f,frozen)
    cfg={'frozen_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'base_revision':'test',
         'budgets':{cap:{'questions':len(frozen[key])} for cap,key in rep.CAPS.items()}}
    if audited:
        cfg['frozen_file']=f.name
        save(root/'frozen.json',{'candidate_only':True})
    save(root/'configuration.json',cfg); rid=rep.digest(cfg)
    save(root/'smoke.json',dict(passed=True,run_id=rid,sample_id='0'))
    for capkey,kind in rep.CAPS.items():
        d=root/capkey; rec=d/'records';rec.mkdir(parents=True);cap=int(capkey)
        save(d/'runtime.json',dict(status='complete',cap=cap,paired_questions=len(frozen[kind]),run_id=rid))
        for i,sample in enumerate(frozen[kind]):
            hashes={}
            for a in rep.ARMS:
                ok=a=='astra'; wrong=a=='clc' and i==0
                bad_close=a=='clc' and i==1
                closed=ok or wrong or bad_close
                valid=closed and not bad_close
                eos=closed
                ids=([17,rep.CLOSE,77,rep.EOS] if valid else [17,rep.CLOSE,rep.CLOSE,rep.EOS]) if closed else [17]*cap
                r=dict(raw_generated_ids=ids,generated_tokens=len(ids),limit_hit=len(ids)==cap,max_new_tokens=cap,
                       thinking_ended=valid,observed_close_boundary=closed,eos_terminated=eos,stop_reason='eos' if eos else 'max_new_tokens',
                       final_answer_produced=valid,parse_error=bad_close,thinking_tokens=1 if closed else cap,final_tokens=int(valid),
                       repetition=dict(suspected_repetition=not closed,repeated_8gram_ratio=0. if closed else .9,
                                       consecutive_block_witness=None if closed else {'block_tokens':8}),
                       thinking_internal_marker_pred='7',thinking_text='Working text',final_text='#### 7' if ok else 'Other')
                m=dict(primary=ok,explicit_prediction='7' if ok else ('9' if wrong else None),explicit_correct=ok,
                       correct_without_eos=False,early_wrong=closed and not ok,natural_eos=eos,forced_close=False,
                       autonomous_close_position=2 if closed else None,close_positions=[2,3] if bad_close else ([2] if closed else []))
                row=dict(index=i,arm=a,cap=cap,run_id=rid,sample=sample,prompt_ids_sha256='shared',error=None,result=r,metrics=m,
                         seconds=1.,end_to_end_seconds=2.,tokens_per_second=4.,memory={'sampled_peak_rss_bytes':33,'process_lifetime_peak_rss_bytes':44})
                if cap==1024 and i==2 and a=='clc':row.update(error={'kind':'timeout'},result=None,metrics=None)
                hashes[a]=seal(rec/f'{i:03d}-{a}.json',row)
            save(rec/f'{i:03d}-pair.json',dict(index=i,cap=cap,sample_id=sample['sample_id'],run_id=rid,arms=hashes))


class WeightReportTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name);make(self.root)

    def modify(self,cap,i,a,edit):
        rec=self.root/str(cap)/'records';path=rec/f'{i:03d}-{a}.json';row=rep.read(path);edit(row)
        pair=rec/f'{i:03d}-pair.json';marker=rep.read(pair);marker['arms'][a]=seal(path,row);save(pair,marker)

    def test_both_caps_distinct_n_strict_close_wrong_and_timing(self):
        report=rep.collect(self.root);x=report['stages']['1024']; y=report['stages']['4096']
        self.assertEqual((x['n'],y['n']),(3,2));self.assertEqual(y['pairs'][0]['sample_id'],'2')
        self.assertEqual(x['arms']['base']['counts']['primary'],0)
        self.assertEqual(x['arms']['base']['counts']['observed_thinking_repetition'],3)
        self.assertEqual(x['arms']['clc']['counts']['explicit_wrong_with_eos'],1)
        self.assertEqual(x['arms']['clc']['counts']['observed_close'],2)
        self.assertEqual(x['arms']['clc']['counts']['valid_close'],1)
        self.assertEqual(x['arms']['clc']['distributions']['end_to_end_seconds']['median'],2.)
        self.assertEqual(x['paired_all']['primary']['astra_minus_base']['treatment_only'],3)
        self.assertEqual(x['paired_all_three_scored']['primary']['astra_minus_base']['treatment_only'],2)
        self.assertEqual(x['paired_all']['primary']['astra_minus_base']['ci95_percentage_points'],[100.,100.])
        self.assertIn('两个预算分别报告',rep.markdown(report))

    def test_one_stage_ignores_incomplete_other_cap(self):
        (self.root/'4096/runtime.json').unlink()
        self.assertEqual(list(rep.collect(self.root,'1024')['stages']),['1024'])
        with self.assertRaises(OSError):rep.collect(self.root)

    def test_reject_resealed_mixed_prompts_invalid_stops_and_wrong_prediction(self):
        self.modify(1024,0,'clc',lambda r:r.update(prompt_ids_sha256='different'))
        with self.assertRaisesRegex(ValueError,'unpaired prompt'):rep.collect(self.root,'1024')
        self.modify(1024,0,'clc',lambda r:r.update(prompt_ids_sha256='shared'))
        self.modify(1024,0,'clc',lambda r:r['result'].update(eos_terminated=False))
        with self.assertRaisesRegex(ValueError,'stopping evidence'):rep.collect(self.root,'1024')
        self.modify(1024,0,'clc',lambda r:r['result'].update(eos_terminated=True))
        self.modify(1024,0,'clc',lambda r:r['metrics'].update(primary=True))
        with self.assertRaisesRegex(ValueError,'V2 score'):rep.collect(self.root,'1024')

    def test_audited_freeze_takes_precedence_and_annotations_do_not_rescore(self):
        root=self.root/'audited';root.mkdir();make(root,audited=True)
        path=root/'annotations.json'
        item=dict(cap=1024,index=0,arm='base',assessment='Correct thinking reference only',
                  evidence=[dict(section='thinking',line_1based=1,excerpt='Working text')])
        save(path,{'records':[item]})
        report=rep.collect(root,'1024',path); self.assertEqual(report['frozen_file'],'frozen_audited.json')
        row=report['stages']['1024']['pairs'][0]['base']
        self.assertEqual(row['human_review'],item);self.assertFalse(row['primary'])
        item['evidence'][0]['excerpt']='not an exact line';save(path,{'records':[item]})
        with self.assertRaisesRegex(ValueError,'does not match'):rep.collect(root,'1024',path)
        cfg=rep.read(root/'configuration.json');cfg['frozen_file']='../frozen.json';save(root/'configuration.json',cfg)
        with self.assertRaisesRegex(ValueError,'Unexpected frozen'):rep.collect(root,'1024')

    def test_receipt_integrity_and_bootstrap_determinism(self):
        p=self.root/'1024/records/001-base.json';r=rep.read(p);r['seconds']=3;save(p,r)
        with self.assertRaisesRegex(ValueError,'hash mismatch'):rep.collect(self.root,'1024')
        rows=[{a:{'failed':False,'primary':i==1 and a=='astra','valid_close':i==2 and a=='clc',
                 'explicit_wrong_with_eos':i==0 and a=='clc'} for a in rep.ARMS} for i in range(4)]
        self.assertEqual(rep.paired_statistics(rows,draws=83),rep.paired_statistics(rows,draws=83))
        self.assertIsNone(rep.paired_statistics([],draws=83)['primary']['astra_minus_base']['ci95_percentage_points'])


if __name__=='__main__':
    unittest.main()
