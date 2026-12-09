import unittest
import torch
from torch import nn
from experiments.full_ternary_g4.reference_dispatch import reference_dispatch

class Expert(nn.Module):
    def __init__(self,number,events):
        super().__init__();self.number=number;self.events=events
        self.weight=nn.Parameter(torch.tensor(float(number+1)))
    def forward(self,x):
        self.events.append((self.number,self._dust_token_ids.tolist()))
        return x*self.weight
class Experts(nn.Module):
    def __init__(self,events):
        super().__init__();self.experts=nn.ModuleList(Expert(i,events) for i in range(4))
    def forward(self,hidden_states,top_k_index,top_k_weights):
        output=torch.zeros_like(hidden_states)
        for expert_id,expert in enumerate(self.experts):
            token,position=torch.where(top_k_index==expert_id)
            if token.numel():
                expert._dust_token_ids=token
                try:contribution=expert(hidden_states[token])*top_k_weights[token,position,None]
                finally:del expert._dust_token_ids
                output.index_add_(0,token,contribution.to(output.dtype))
        return output
class Model(nn.Module):
    def __init__(self,events):super().__init__();self.layer=Experts(events)

class DispatchTests(unittest.TestCase):
    def compare(self,idx):
        torch.manual_seed(11);events=[];model=Model(events)
        x=torch.randn(idx.shape[0],3,requires_grad=True)
        weights=torch.rand(idx.shape,requires_grad=True)
        old=model.layer(x,idx,weights);old_events=list(events);old_grads=torch.autograd.grad(old.sum(),(x,weights,*(e.weight for e in model.layer.experts)),allow_unused=True) if old.requires_grad else None
        events.clear()
        with reference_dispatch(model,experts_type=Experts):
            result=model.layer(x,idx,weights)
            self.assertEqual(events,old_events)
            torch.testing.assert_close(result,old,rtol=0,atol=0)
            grads=torch.autograd.grad(result.sum(),(x,weights,*(e.weight for e in model.layer.experts)),allow_unused=True) if result.requires_grad else None
            for a,b in zip(grads or (),old_grads or ()):
                if a is None or b is None:self.assertIs(a,b)
                else:torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertNotIn('forward',model.layer.__dict__)
        self.assertTrue(all(not hasattr(e,'_dust_token_ids') for e in model.layer.experts))
    def test_order_duplicate_and_empty(self):
        self.compare(torch.tensor([[2,0,2],[3,2,0],[0,1,3]],dtype=torch.long))
        self.compare(torch.empty((0,2),dtype=torch.long))
    def test_restores_forward_on_exception(self):
        model=Model([])
        with self.assertRaisesRegex(RuntimeError,'stop'):
            with reference_dispatch(model,experts_type=Experts):raise RuntimeError('stop')
        self.assertNotIn('forward',model.layer.__dict__)
    def test_invalid_ids_are_ignored_and_single_slot(self):
        self.compare(torch.tensor([[4],[-1],[2],[2]],dtype=torch.long))
    def test_nested_context_rejected_without_breaking_outer(self):
        model=Model([])
        with reference_dispatch(model,experts_type=Experts):
            with self.assertRaisesRegex(RuntimeError,'already active'):
                with reference_dispatch(model,experts_type=Experts):pass
            self.assertEqual(model.layer(torch.ones(1,2),torch.tensor([[1]]),torch.ones(1,1)).tolist(),[[2.0,2.0]])
        self.assertNotIn('forward',model.layer.__dict__)
    def test_dust_id_removed_when_expert_raises(self):
        model=Model([])
        def fail(_):raise RuntimeError('expert failure')
        model.layer.experts[1].forward=fail
        with reference_dispatch(model,experts_type=Experts):
            with self.assertRaisesRegex(RuntimeError,'expert failure'):
                model.layer(torch.ones(1,2),torch.tensor([[1]]),torch.ones(1,1))
        self.assertFalse(hasattr(model.layer.experts[1],'_dust_token_ids'))
        self.assertNotIn('forward',model.layer.__dict__)
