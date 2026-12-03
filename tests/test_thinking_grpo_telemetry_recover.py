import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import thinking_grpo_v1_formal_recover as r


class RecoveryTests(unittest.TestCase):
    def test_bounded_grace_and_unchanged_real_emergency(self):
        self.assertEqual(r.blind_limit(20*r.GIB,6*r.GIB,False,0.),120)
        for x in [(8,6,False,0.),(20,2,False,0.),(20,6,True,0.),(20,6,False,21.),(20,6,False,None)]:
            a,b,c,d=x;assert r.blind_limit(a*r.GIB,b*r.GIB,c,d)==15
        g=r.sft.guard_lib.WindowsGuard()
        assert g.sample(0,0,5*r.GIB,100*r.MIB,0.)[1] is None
        assert g.sample(6,0,5*r.GIB,100*r.MIB,0.)[1]=='windows_commit_critical'
        assert g.sample(6.1,0,5*r.GIB,0,0.)[1]=='windows_commit_exhausted'

    def test_real_subprocess_stalls_restarts_and_reaps(self):
        code='''from pathlib import Path
import sys,time
p=Path(sys.argv[1]); first=not p.exists();p.touch()
print('PID 123',flush=True)
print('2000 10 9000' if first else '2000 10 9900',flush=True)
if first:
 time.sleep(4)
else:
 for _ in range(30):
  print('2000 10 9900',flush=True); time.sleep(.01)
'''
        with tempfile.TemporaryDirectory() as tmp,patch.dict(r.POLICY,dict(fresh_seconds=.04,collector_stall_seconds=.09,collector_start_seconds=.5)):
            p=Path(tmp);c=r.Collector(p,[sys.executable,'-u','-c',code,str(p/'flag')]);c.backoff=.01
            saw=set()
            try:
                end=time.monotonic()+3
                while time.monotonic()<end:
                    s,age=c.tick(.008)
                    if s is None and age is not None:saw.add('gap')
                    if s is not None:saw.add(s['windows_commit'])
                    if 9890 in saw:break
                    time.sleep(.005)
                assert saw=={8990,'gap',9890},saw
                self.assertEqual((c.launches,c.reaped,c.recoveries),(2,1,1))
            finally:c.close()
            self.assertEqual(c.launches,c.reaped)
            log=[json.loads(x) for x in (p/'windows_events.jsonl').read_text().splitlines()]
            assert any(x['event']=='collector_error' and 'stopped delivering' in x['reason'] for x in log)
            assert any(x['event']=='telemetry_recovered' and x['outage_seconds']>0 for x in log)
