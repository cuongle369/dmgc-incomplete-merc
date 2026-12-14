import unittest
import torch
from src.improved import ImprovedGraphNet, ValidationStopper, gate_supervision_loss
from src.net import GraphNet


class ImprovedChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_gate_initialization_and_masked_inputs(self):
        torch.manual_seed(42)
        base = ImprovedGraphNet([7,5,9],2,2,4,'baseline_ls').eval()
        torch.manual_seed(42)
        gate = ImprovedGraphNet([7,5,9],2,2,4,'supervised_gate_ls').eval()
        for k,v in base.state_dict().items():
            self.assertTrue(torch.equal(v,gate.state_dict()[k]))
        self.assertEqual(sum(p.numel() for p in gate.parameters())-sum(p.numel() for p in base.parameters()),289)
        x=[torch.randn(5,w) for w in [7,5,9]]; sp=torch.zeros(5)
        for bits in range(8):
            m=torch.tensor([(bits>>i)&1 for i in range(3)]).float().expand(5,-1)
            a=base(x,m,sp);b=gate(x,m,sp)
            self.assertTrue(torch.allclose(a['logits'],b['logits'],atol=1e-6))
            hidden=[torch.where(m[:,i,None].bool(),v,torch.full_like(v,float('nan'))) for i,v in enumerate(x)]
            self.assertTrue(torch.equal(b['logits'],gate(hidden,m,sp)['logits']))
            self.assertTrue(torch.isfinite(b['logits']).all())
            if bits==0:self.assertEqual(b['gate'].abs().sum().item(),0)

    def test_same_modality_edges_without_self_loops_or_hidden_sources(self):
        model=ImprovedGraphNet([7,5,9],2,2,4,'baseline_ls').eval()
        allowed=[];original=model.attend
        def capture(q,k,v,edges,bias=None):
            allowed.append(edges.detach());return original(q,k,v,edges,bias)
        model.attend=capture
        x=[torch.randn(3,w) for w in [7,5,9]]
        model(x,torch.tensor([[1,0,0],[1,0,0],[0,0,0.]]),torch.zeros(3))
        for edges in allowed[:2]:
            self.assertTrue(edges[3,0])  # text of utterance 1 receives text of utterance 0
            self.assertFalse(edges.diag().any())
            self.assertFalse(edges[:,6:].any())  # missing targets never become sources
        legacy=GraphNet([7,5,9],'modality','no_recovery',2,2,4)
        self.assertFalse(legacy.same_modality)

    def test_gate_loss_only_routes_gate_gradients(self):
        logits=torch.tensor([0.,0.,0.,0.],requires_grad=True)
        local=torch.tensor([[3.,0.],[0.,3.],[3.,0.],[0.,3.]],requires_grad=True)
        context=torch.tensor([[0.,3.],[3.,0.],[3.,0.],[3.,0.]],requires_grad=True)
        out=dict(local=local,context=context,available=torch.tensor([1,1,1,0]).bool(),gate_logit=logits)
        gate_supervision_loss(out,torch.zeros(4,dtype=torch.long)).backward()
        self.assertGreater(logits.grad[0].item(),0)  # prefer Local
        self.assertLess(logits.grad[1].item(),0)     # prefer Context
        self.assertTrue(torch.equal(logits.grad[2:],torch.zeros(2)))
        self.assertIsNone(local.grad);self.assertIsNone(context.grad)

    def test_validation_stopping_ties_minimum_and_cap(self):
        stop=ValidationStopper()
        for epoch in range(36):
            improved,done=stop.update(epoch,.5)
            self.assertEqual(improved,epoch==0)
            self.assertEqual(done,epoch==35)
        stop=ValidationStopper(100,35,15)
        for epoch in range(101):
            _,done=stop.update(epoch,epoch/101)
            self.assertEqual(done,epoch==100)


if __name__=='__main__':unittest.main()
