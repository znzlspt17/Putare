import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quant
import dust_distill
from dust_depth_grouped import _depth_grouped_step, depth_grouped_step, warm_depth_grouped_projection


RECIPE = {'nrep': 2, 'draws': 2, 'sigma': 0.1, 'lr': 0.001, 'momentum': 0.9}


def packed(rows):
    return quant.PackedTernary(torch.randint(-1, 2, (rows, 64)), torch.rand(rows, 1) + 0.2,
                               torch.ones(64, dtype=torch.int8))


class Layer(nn.Module):
    def __init__(self, active):
        super().__init__()
        self.q_proj = quant.TernaryLinear(packed(64)) if active else None

    def forward(self, hidden, **kwargs):
        return hidden + self.q_proj(hidden) * 0.01 if self.q_proj is not None else hidden


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_kv_shared_layers=0, hidden_size_per_layer_input=0)
        self.embed_tokens = quant.TiedEmbedding(packed(8))
        self.layers = nn.ModuleList(Layer(i in (0, 10, 20)) for i in range(30))

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, use_cache=False):
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=hidden)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Module()
        self.base.model = Backbone()
        self.base.lm_head = quant.TiedHead(self.base.model.embed_tokens.packed)
        self.base.config = SimpleNamespace(final_logit_softcapping=30.0)


def cache():
    return {'input_ids': torch.tensor([[1, 2, 3, 4, 5]]),
            'mask': torch.tensor([[False, True, True, True]]),
            'indices': torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4]]]),
            'probabilities': torch.tensor([[[0.4, 0.3], [0.35, 0.25],
                                             [0.3, 0.25], [0.4, 0.2]]])}


def test_depth_cached_update_matches_full_grouped_update_without_autograd(monkeypatch):
    torch.manual_seed(97)
    models = [Model().eval(), Model().eval()]
    models[1].load_state_dict(models[0].state_dict())
    results = []
    for model, use_prefix in zip(models, (True, False)):
        optimizer, params = dust_distill.dust_optimizer(model, quant, RECIPE)
        monkeypatch.setattr(torch.Tensor, 'backward', lambda *_a, **_kw: pytest.fail('autograd used'))
        results.append(_depth_grouped_step(model, quant, cache(), optimizer, RECIPE, seed=42,
                                           expected_scales=4, use_prefix=use_prefix))
        assert all('forward' not in layer.__dict__ for layer in model.base.model.layers)
        assert len(params) == 4
    for a, b in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert results[0]['decoder_calls'] == 4
    assert results[0]['groups'][1]['skipped_layers'] == 10
    assert results[0]['groups'][2]['skipped_layers'] == 20


def test_depth_grouped_rejects_unsupported_recipe_or_configuration():
    torch.manual_seed(3)
    model = Model().eval()
    optimizer, _ = dust_distill.dust_optimizer(model, quant, RECIPE)
    with pytest.raises(ValueError, match='nrep|draws'):
        _depth_grouped_step(model, quant, cache(), optimizer, {**RECIPE, 'draws': 4}, seed=3,
                            expected_scales=4)
    model.base.model.config.num_kv_shared_layers = 1
    with pytest.raises(ValueError, match='shared KV'):
        _depth_grouped_step(model, quant, cache(), optimizer, RECIPE, seed=3, expected_scales=4)
    model.base.model.config.num_kv_shared_layers = 0
    with pytest.raises(ValueError, match='236'):
        depth_grouped_step(model, quant, cache(), optimizer, RECIPE, seed=3)


def test_warm_projection_preserves_parameters_and_refuses_oversize():
    model = Model().eval()
    before = [p.detach().clone() for p in model.parameters()]
    warm_depth_grouped_projection(model, quant, 5)
    for original, current in zip(before, model.parameters()):
        torch.testing.assert_close(original, current, rtol=0, atol=0)
    with pytest.raises(ValueError, match='capture budget'):
        warm_depth_grouped_projection(model, quant, 10**9)


def test_prefix_forward_restored_after_failure():
    model = Model().eval()
    optimizer, _ = dust_distill.dust_optimizer(model, quant, RECIPE)
    original = model.base.model.layers[10].forward
    calls = 0
    def fail_during_group(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError('intentional failure')
        return original(*args, **kwargs)
    model.base.model.layers[10].forward = fail_during_group
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(RuntimeError, match='intentional'):
        _depth_grouped_step(model, quant, cache(), optimizer, RECIPE, seed=3, expected_scales=4)
    assert model.base.model.layers[10].forward is fail_during_group
    assert all('forward' not in layer.__dict__ for layer in model.base.model.layers[:10])
    for original_p, current in zip(before, model.parameters()):
        torch.testing.assert_close(original_p, current, rtol=0, atol=0)
