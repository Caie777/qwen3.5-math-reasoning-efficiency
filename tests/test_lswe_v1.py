import math
import unittest
from scripts import lswe_v1 as v


class LSWE(unittest.TestCase):
    def test_proxy_is_not_index_order(self):
        self.assertEqual(v.group_ids([.2,.3,-.3,.0],[1,9,3,0]),[2,1,0,3])

    def test_exact_standard_dpo_gradient(self):
        try:import torch
        except ImportError:self.skipTest('torch unavailable')
        c=torch.tensor(-20.,requires_grad=True,dtype=torch.float64);r=torch.tensor(-29.,requires_grad=True,dtype=torch.float64)
        x=-torch.nn.functional.logsigmoid(v.BETA*((c-r)-(-18+24)));x.backward()
        loss,dc,m=v.dpo_logps(-20,-29,-18,-24)
        self.assertAlmostEqual(m,3);self.assertAlmostEqual(loss,x.item());self.assertAlmostEqual(dc,c.grad.item());self.assertAlmostEqual(-dc,r.grad.item())
        self.assertAlmostEqual(v.dpo_logps(-20,-29,-20,-29)[0],math.log(2))
        torch.testing.assert_close(v.alpha(torch.zeros(8)),torch.full((8,),6.))

    def test_tiled_logp_matches_dense_loss_and_gradient(self):
        from types import SimpleNamespace
        import torch as t
        model=t.nn.Module(); model.register_parameter('theta',t.nn.Parameter(t.tensor(.2)))
        e=v.Editable.__new__(v.Editable);e.t=t; e.e=SimpleNamespace(model=model,resource=lambda:None)
        e.head=t.nn.Linear(3,13,bias=False);e.head.requires_grad_(False)
        def body(input_ids,**kw):
            x=input_ids.float()/13
            h=t.stack((x,x*model.theta,t.sin(x)),dim=-1)
            return SimpleNamespace(last_hidden_state=h)
        e.body=body
        p=[3,4,8];y=[n%13 for n in range(70)]
        logp,(hs,d)=e.logp(p,y,grad=True);hs.backward(d)
        g=model.theta.grad.item();model.theta.grad=None
        z=e.head(body(t.tensor([p+y[:-1]])).last_hidden_state[0,len(p)-1:])
        dense=-t.nn.functional.cross_entropy(z,t.tensor(y),reduction='sum');dense.backward()
        self.assertAlmostEqual(logp,dense.item(),places=4)
        self.assertAlmostEqual(g,model.theta.grad.item(),places=5)

    def test_gate_preserves_correctness_and_wrong_eos(self):
        def rs(n,w,l,fail=0):return dict(counts=dict(primary=n,explicit_wrong_with_eos=w),lengths=dict(mean=l),failed=fail)
        b=rs(7,1,3000)
        self.assertIsNone(v.gate({'arms':{'clc':b,'sft':rs(8,2,2500),'dpo':rs(7,0,2750)}})['selected'])
        self.assertEqual(v.gate({'arms':{'clc':b,'sft':rs(7,1,2700),'dpo':rs(8,1,2950)}})['selected'],'dpo')
        self.assertIsNone(v.gate({'arms':{'clc':b,'sft':rs(9,0,2000,1)}})['selected'])

if __name__=='__main__':unittest.main()
