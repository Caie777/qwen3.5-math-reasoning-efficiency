import unittest

from scripts.lswe_v2_lowmem import grouped_rule


class DeltaNetGroups(unittest.TestCase):
    def test_outputs_carry_and_all_input_gradients(self):
        try:
            import torch as t
            from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as original
        except ImportError as e:self.skipTest(str(e))
        t.set_num_threads(1);t.manual_seed(3)
        n=277
        data=[t.randn(1,n,2,6)*.2 for _ in range(3)]+[-t.rand(1,n,2)*.5,t.rand(1,n,2)]
        dy=t.randn(1,n,2,6); dc=t.randn(1,2,6,6)
        outcomes=[]
        for f in (original,lambda *a,**kw:grouped_rule(original,*a,**kw)):
            xs=[x.clone().requires_grad_() for x in data];y,c=f(*xs,output_final_state=True,use_qk_l2norm_in_kernel=True)
            (y.mul(dy).sum()+c.mul(dc).sum()).backward()
            outcomes.append((y,c,*(x.grad for x in xs)))
        for a,b in zip(*outcomes):t.testing.assert_close(a,b,rtol=2e-4,atol=2e-6)

if __name__=='__main__':unittest.main()
