import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.expert80_ternary.putare_ternary import quantization as expert_quant
from expert_packed_hip import packed_experts


def make_expert():
    torch.manual_seed(123)
    codes = torch.randint(-1, 2, (17, 256), dtype=torch.int8)
    scales = torch.rand(17, 2, dtype=torch.float32)
    signs = torch.randint(0, 2, (256,), dtype=torch.int8).mul(2).sub(1)
    return expert_quant.TernaryLinear(codes, scales, signs, 256)


def fake_packed(rotated, packed_codes, s0, log_mult, *, group, arithmetic, effective_scales):
    assert group == 128 and rotated.shape[-1] == 256
    assert arithmetic == ('bf16_reference' if rotated.dtype == torch.bfloat16 else 'fp32')
    expected_scale = s0 * log_mult.exp()
    if arithmetic == 'bf16_reference':
        expected_scale = expected_scale.bfloat16().float()
    torch.testing.assert_close(effective_scales, expected_scale)
    raw = packed_codes.reshape(17, 64)
    values = torch.stack([(raw >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1)
    values = values.reshape(17, 256).to(torch.int8)
    values = torch.where(values == 2, -torch.ones_like(values), values).to(rotated.dtype)
    weights = values.reshape(17, 2, 128) * effective_scales.to(rotated.dtype).unsqueeze(-1)
    return torch.mm(rotated, weights.reshape(17, 256).T)


def test_expert_direct_path_bypasses_unpack_and_dense_and_restores(monkeypatch):
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    x = torch.randn(2, 3, 256).bfloat16()
    before = {k: v.clone() for k, v in expert.state_dict().items()}
    with torch.no_grad():
        expected = model(x)
        monkeypatch.setattr(expert_quant, 'unpack_codes', lambda *_a, **_kw: pytest.fail('expert unpacked'))
        monkeypatch.setattr(expert_quant.F, 'linear', lambda *_a, **_kw: pytest.fail('dense expert matrix'))
        monkeypatch.setattr(expert, 'rotate_input', lambda *_a, **_kw: pytest.fail('unchecked signs per dispatch'))
        with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
            actual = model(x)
        assert 'forward' not in expert.__dict__
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.01)
    assert all(torch.equal(before[k], v) for k, v in expert.state_dict().items())


def test_direct_path_rejects_non_hip_and_restores_after_error():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    with torch.no_grad():
        with pytest.raises(ValueError, match='ROCm'):
            with packed_experts(model):
                pass
        with pytest.raises(RuntimeError, match='operator failed'):
            with packed_experts(model, _operator=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('operator failed')),
                                _allow_cpu=True):
                model(torch.randn(1, 256).bfloat16())
        assert 'forward' not in expert.__dict__


def test_direct_path_rejects_wrong_group_or_block():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    expert.group = 64
    with torch.no_grad(), pytest.raises(ValueError, match='group|block'):
        with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
            pass


def test_fp32_expert_dispatch_keeps_fp32():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    inputs = torch.randn(4, 256)
    with torch.no_grad():
        expected = model(inputs)
        with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
            actual = model(inputs)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_rejects_expert_mutation_during_dispatch():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    with torch.no_grad(), packed_experts(model, _operator=fake_packed, _allow_cpu=True):
        expert.log_mult.add_(1)
        with pytest.raises(RuntimeError, match='changed'):
            model(torch.randn(1, 256).bfloat16())


def test_rejects_invalid_signs_before_first_dispatch():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    expert.signs[0] = 0
    with torch.no_grad(), pytest.raises(ValueError, match='signs'):
        with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
            pytest.fail('invalid signs reached execution')


def test_rejects_unversioned_expert_tensors():
    with torch.inference_mode():
        expert = make_expert()
        model = nn.Sequential(expert).eval()
        with pytest.raises(ValueError, match='version'):
            with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
                pass


def test_restores_existing_instance_forward_and_rejects_nested_context():
    expert = make_expert()
    model = nn.Sequential(expert).eval()
    original = lambda x: x
    expert.forward = original
    with torch.no_grad():
        with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
            with pytest.raises(RuntimeError, match='already active'):
                with packed_experts(model, _operator=fake_packed, _allow_cpu=True):
                    pass
        assert expert.forward is original


def test_dust_runner_enters_hip_only_for_update_and_records_checkpoint(tmp_path, monkeypatch):
    import run

    model = nn.Module()
    model.scale = nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    cache_dir = tmp_path / 'cache'
    run.save_tensor(cache_dir / '0000.pt', {'input_ids': torch.tensor([[1, 2]]),
                    'mask': torch.tensor([[True]]), 'indices': torch.tensor([[[0]]]),
                    'probabilities': torch.tensor([[[0.5]]])})
    events = []
    @contextmanager
    def fake_context(obj):
        assert obj is model and not torch.is_grad_enabled()
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')
    def optimizer_factory(obj, quant, recipe):
        return torch.optim.SGD([obj.scale], lr=recipe['lr']), {'scale': obj.scale}
    def step(obj, quant, cache, optimizer, recipe, **kwargs):
        assert events == ['enter']
        obj.scale.add_(0.25)
        return {'loss': 1.0}
    monkeypatch.setitem(sys.modules, 'expert_packed_hip', SimpleNamespace(packed_experts=fake_context))
    monkeypatch.setitem(sys.modules, 'dust_distill', SimpleNamespace(dust_optimizer=optimizer_factory, dust_step=step))
    output = tmp_path / 'out'
    run.training_steps(model, None, cache_dir, 1, output, 'cpu', expert_backend='hip')
    assert events == ['enter', 'exit']
    assert run.load_tensor(output / 'dust-distill.pt')['expert_backend'] == 'hip_g128_bf16_v1'
    with pytest.raises(ValueError, match='checkpoint'):
        run.training_steps(model, None, cache_dir, 1, output, 'cpu', expert_backend='reference')


def test_grouped_context_composes_routing_and_selects_wmma_at_32_rows(monkeypatch):
    from expert_packed_hip import packed_grouped_experts

    class RoutingExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts=nn.ModuleList()
            for seed in (1,2):
                torch.manual_seed(seed)
                codes=torch.randint(-1,2,(256,256),dtype=torch.int8)
                scales=torch.rand(256,2,dtype=torch.float32)
                signs=torch.randint(0,2,(256,),dtype=torch.int8).mul(2).sub(1)
                self.experts.append(expert_quant.TernaryLinear(codes,scales,signs,256))
        def forward(self, hidden, ids, weights):
            out=torch.zeros_like(hidden)
            for token in range(hidden.shape[0]):
                for slot in range(ids.shape[1]):
                    expert=self.experts[int(ids[token,slot])]
                    out[token]+=expert(hidden[token:token+1])[0]*weights[token,slot]
            return out
    model=RoutingExperts().eval()
    hidden=torch.randn(63,256).bfloat16()
    ids=torch.tensor([[0]]*31+[[1]]*32)
    weights=torch.ones(63,1,dtype=torch.bfloat16)
    seen=[]
    def op(rotated, packed_codes,s0,log_mult,*,group,arithmetic,effective_scales):
        seen.append((rotated.shape[0],rotated.dtype,group,arithmetic))
        expected=(s0*log_mult.exp()).bfloat16().float()
        torch.testing.assert_close(effective_scales,expected)
        raw=packed_codes.reshape(256,64)
        values=torch.stack([(raw>>shift)&3 for shift in (0,2,4,6)],dim=-1).reshape(256,256)
        values=torch.where(values==2,-torch.ones_like(values,dtype=torch.int8),values.to(torch.int8)).bfloat16()
        weights=(values.reshape(256,2,128)*effective_scales.bfloat16().unsqueeze(-1)).reshape(256,256)
        result=rotated.bfloat16()@weights.T
        return result.float() if arithmetic=='wmma_bf16' else result
    with torch.no_grad():
        expected=model(hidden,ids,weights)
        with packed_grouped_experts(model,_operator=op,_allow_cpu=True,_experts_type=RoutingExperts):
            actual=model(hidden,ids,weights)
            assert model._reference_dispatch_active
            assert all(e._packed_hip_expert_active for e in model.experts)
        assert 'forward' not in model.__dict__
        assert all('forward' not in e.__dict__ for e in model.experts)
    assert seen==[(31,torch.bfloat16,128,'bf16_reference'),(32,torch.float32,128,'wmma_bf16')]
    torch.testing.assert_close(actual,expected,atol=0.03,rtol=0.01)


def test_grouped_context_restores_routing_after_operator_failure():
    from expert_packed_hip import packed_grouped_experts
    class RoutingExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts=nn.ModuleList([make_expert()])
        def forward(self,*args):
            return 'original'
    model=RoutingExperts().eval()
    def fail(*args,**kwargs):
        raise RuntimeError('failed operator')
    with torch.no_grad():
        with pytest.raises(RuntimeError,match='failed operator'):
            with packed_grouped_experts(model,_operator=fail,_allow_cpu=True,_experts_type=RoutingExperts):
                model(torch.randn(1,256).bfloat16(),torch.zeros(1,1,dtype=torch.long),torch.ones(1,1))
        assert 'forward' not in model.__dict__
        assert 'forward' not in model.experts[0].__dict__


def test_grouped_context_keeps_fp32_scalar_for_32_rows():
    from expert_packed_hip import packed_grouped_experts
    class RoutingExperts(nn.Module):
        def __init__(self):
            super().__init__()
            codes=torch.ones(256,256,dtype=torch.int8)
            self.experts=nn.ModuleList([expert_quant.TernaryLinear(codes,torch.ones(256,2),
                                                                  torch.ones(256,dtype=torch.int8),256)])
        def forward(self,*args):
            raise AssertionError('reference dispatch was not installed')
    model=RoutingExperts().eval()
    calls=[]
    def op(rotated,codes,s0,log_mult,*,group,arithmetic,effective_scales):
        calls.append((rotated.dtype,arithmetic,rotated.shape[0]))
        return torch.zeros((rotated.shape[0],256),dtype=rotated.dtype)
    with torch.no_grad(), packed_grouped_experts(model,_operator=op,_allow_cpu=True,_experts_type=RoutingExperts):
        output=model(torch.ones(32,256),torch.zeros(32,1,dtype=torch.long),torch.ones(32,1))
    assert output.shape==(32,256) and output.dtype==torch.float32
    assert calls==[(torch.float32,'fp32',32)]
