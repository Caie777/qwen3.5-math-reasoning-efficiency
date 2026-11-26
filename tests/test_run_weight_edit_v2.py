import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_weight_edit_v2 as v2
from scripts import report_weight_edit_v2 as report


class RunnerTests(unittest.TestCase):
    def test_numeric_token_end(self):
        class Tok:
            def decode(self, ids, **kw):
                return ''.join(['Step: ', '5', '\n', '#### ', '5', '<eos>'][i] for i in ids)
        tok=Tok(); ids=list(range(6))
        self.assertEqual(v2.numeric_evidence(tok, dict(raw_generated_ids=ids,raw_generated_text=tok.decode(ids),final_text='#### 5'),
                         dict(explicit_prediction='5',explicit_correct=True),'5',type('Ex',(),{'normalize_number':str.strip}))['correct_to_submission_tokens'],3)

    def test_interrupted_arm_resume_pairing_and_mode_order(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); cfg={'test':True}; sample=dict(sample_id='a', question='q',answer='#### 5',gt='5')
            off={**sample,'sample_id':'b'}
            v2.old.publish(root/'frozen.json',{'on':[sample],'off':[off]})
            calls=[]
            def child(cmd, **kwargs):
                mode=cmd[cmd.index('--mode')+1]; arm=cmd[cmd.index('--worker')+1]; calls.append((mode,arm))
                if len(calls)==2: raise RuntimeError('worker interruption')
                row=dict(index=0,cap=v2.MODES[mode][1],mode=mode,arm=arm,sample=sample if mode=='on' else off,
                         run_id=v2.old.digest(cfg),prompt_ids_sha256='same',error=None)
                row['arm_sha256']=v2.old.digest(row)
                v2.old.publish(v2.record_path(root,mode,0,arm),row)
                v2.seal(root,cfg,mode,0,row['sample'])
            with patch.dict(v2.MODES,{'on':(1,4096,1800),'off':(1,256,300)}), \
                 patch.object(v2,'configuration',return_value=(cfg,lambda:None)), \
                 patch.object(v2.subprocess,'run',side_effect=child), \
                 patch.object(report,'collect',return_value={}), patch.object(report,'markdown',return_value='report'):
                with self.assertRaisesRegex(RuntimeError,'interruption'):
                    v2.orchestrate(root,False,False)
                self.assertTrue(v2.record_path(root,'on',0,'base').is_file())
                self.assertFalse((root/'off').exists())
                v2.orchestrate(root,True,False)
            self.assertEqual(calls,[('on','base'),('on','clc'),('on','clc'),('off','base'),('off','clc')])
            self.assertTrue((root/'complete.json').is_file())
            self.assertTrue(v2.record_path(root,'off',0,'pair').is_file())
            self.assertEqual((root/'SUMMARY.md').read_text(),'report')


if __name__=='__main__': unittest.main()
