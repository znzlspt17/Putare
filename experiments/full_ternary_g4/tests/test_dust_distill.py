import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import quant
from dust_distill import _embedding_projection, _linear_projection, _token_losses, dust_optimizer, dust_step


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.emb = quant.TiedEmbedding(quant.PackedTernary(torch.randint(-1, 2, (8, 64)), torch.ones(8, 1), torch.ones(64)))
        self.proj = quant.TernaryLinear(quant.PackedTernary(torch.randint(-1, 2, (64, 64)), torch.ones(64, 1), torch.ones(64)))
        self.head = quant.TiedHead(self.emb.packed)
        self.expert = nn.Linear(64, 64, bias=False)

    def decoder(self, ids, attention):
        x = self.emb(ids)
        return self.proj(x) + self.expert(x).detach()

    def logits(self, hidden):
        return self.head(hidden)


RECIPE = {'nrep': 2, 'draws': 2, 'sigma': 0.1, 'lr': 0.001, 'momentum': 0.9}


def test_dust_updates_only_new_scales_and_ties_embedding_and_head(monkeypatch):
    model = ToyModel()
    cache = {'input_ids': torch.tensor([[1, 2, 3]]),
             'mask': torch.tensor([[True, True]]),
             'indices': torch.tensor([[[0, 1], [1, 2]]]),
             'probabilities': torch.tensor([[[0.4, 0.3], [0.35, 0.25]]])}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    buffers = {n: p.detach().clone() for n, p in model.named_buffers()}
    optimizer, named = dust_optimizer(model, quant, RECIPE)
    assert len(named) == 2
    assert not any(p.requires_grad for p in model.parameters())
    monkeypatch.setattr(torch.Tensor, 'backward', lambda *_a, **_kw: pytest.fail('autograd invoked'))
    result = dust_step(model, quant, cache, optimizer, RECIPE, seed=9,
                       decoder=model.decoder, head=model.logits, token_chunk_size=1)
    assert result['updated_sites'] == 3
    assert result['forward_count'] == 7
    assert set(result['site_gradient_norms']) == {'emb', 'proj', 'head'}
    assert result['site_gradient_norms']['emb'] > 0
    assert result['site_gradient_norms']['head'] > 0
    assert not torch.equal(model.emb.packed.log_mult, before['emb.packed.log_mult'])
    assert not torch.equal(model.proj.packed.log_mult, before['proj.packed.log_mult'])
    assert torch.equal(model.expert.weight, before['expert.weight'])
    assert all(torch.equal(x, buffers[n]) for n, x in model.named_buffers())


def test_recipe_rejects_single_draw_and_optimizer_mismatch():
    model = ToyModel()
    with pytest.raises(ValueError, match='nrep|draws'):
        dust_optimizer(model, quant, {**RECIPE, 'nrep': 1})
    optimizer, _ = dust_optimizer(model, quant, RECIPE)
    with pytest.raises(ValueError, match='optimizer'):
        dust_step(model, quant, {}, torch.optim.SGD(model.expert.parameters(), lr=1), RECIPE,
                  seed=1, decoder=model.decoder, head=model.logits)


def test_local_linear_and_tied_embedding_projections_match_autograd():
    model = ToyModel()
    packed = model.emb.packed
    ids = torch.tensor([[2, 2, 3]])
    inputs = torch.randn(1, 3, 64)
    head_error = torch.randn(1, 3, 8)
    embed_error = torch.randn(1, 3, 64)
    packed.log_mult.requires_grad_(True)
    expected = torch.autograd.grad(
        (model.head(inputs) * head_error).sum() + (model.emb(ids) * embed_error).sum(),
        packed.log_mult,
    )[0]
    actual = torch.zeros_like(packed.log_mult)
    with torch.no_grad():
        _linear_projection(packed, inputs, head_error, quant, actual)
        _embedding_projection(model.emb, ids, embed_error, quant, actual)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)


def test_flattened_router_matches_batched_token_order():
    class RouterModel(ToyModel):
        def __init__(self, flattened):
            super().__init__()
            self.flattened = flattened
            self.router = quant.TernaryLinear(quant.PackedTernary(
                torch.randint(-1, 2, (80, 64)), torch.ones(80, 1), torch.ones(64)))

        def decoder(self, ids, attention):
            x = self.emb(ids)
            input_ = x.reshape(-1, 64) if self.flattened else x
            routed = self.router(input_).reshape(1, -1, 80)
            return self.proj(x) + routed[..., :64] * 0.01

    cache = {'input_ids': torch.tensor([[1, 2, 3, 4, 5]]),
             'mask': torch.tensor([[False, True, False, True]]),
             'indices': torch.tensor([[[0, 1], [1, 2], [0, 3], [2, 4]]]),
             'probabilities': torch.tensor([[[0.4, 0.3], [0.35, 0.25],
                                              [0.3, 0.3], [0.4, 0.2]]])}
    models = [RouterModel(False), RouterModel(True)]
    models[1].load_state_dict(models[0].state_dict())
    for model in models:
        optimizer, _ = dust_optimizer(model, quant, RECIPE)
        dust_step(model, quant, cache, optimizer, RECIPE, seed=9,
                  decoder=model.decoder, head=model.logits, token_chunk_size=2)
    for (name, actual), (_, expected) in zip(models[1].named_parameters(), models[0].named_parameters()):
        torch.testing.assert_close(actual, expected, msg=lambda msg: f'{name}: {msg}')


def test_tail_loss_preserves_small_probability_mass():
    logits = torch.tensor([[[20.0, 0.0, 0.0]]])
    indices = torch.tensor([[[0]]])
    probabilities = torch.tensor([[[0.5]]])
    mask = torch.tensor([[True]])
    expected = 0.5 * (torch.logsumexp(logits, -1) - logits[..., 0])
    expected += 0.5 * (torch.logsumexp(logits, -1) - torch.logsumexp(logits[..., 1:], -1))
    torch.testing.assert_close(_token_losses(logits, indices, probabilities, mask), expected)


def test_causal_suffix_credits_prompt_and_keeps_head_token_local():
    class CausalModel(ToyModel):
        def decoder(self, ids, attention):
            x = self.emb(ids)
            return self.proj(x).cumsum(dim=1)

    cache = {'input_ids': torch.tensor([[1, 2, 3, 4]]),
             'mask': torch.tensor([[False, False, True]]),
             'indices': torch.tensor([[[0, 1], [1, 2], [2, 3]]]),
             'probabilities': torch.tensor([[[0.4, 0.3], [0.35, 0.25], [0.3, 0.25]]])}
    models = [CausalModel(), CausalModel()]
    models[1].load_state_dict(models[0].state_dict())
    results = []
    for model, mode in zip(models, ['same_token', 'causal_suffix']):
        optimizer, _ = dust_optimizer(model, quant, RECIPE)
        results.append(dust_step(model, quant, cache, optimizer, RECIPE, seed=9,
                                 decoder=model.decoder, head=model.logits, token_chunk_size=1,
                                 credit_mode=mode))
    assert results[0]['site_gradient_norms']['head'] == results[1]['site_gradient_norms']['head']
    assert not torch.equal(models[0].emb.packed.log_mult[1], models[1].emb.packed.log_mult[1])
    assert results[0]['credit_mode'] == 'same_token'
    assert results[1]['credit_mode'] == 'causal_suffix'


def test_paired_draw_batch_preserves_the_scale_update_with_one_decoder_call():
    class FlattenedRouter(ToyModel):
        def __init__(self):
            super().__init__()
            self.router = quant.TernaryLinear(quant.PackedTernary(
                torch.randint(-1, 2, (80, 64)), torch.ones(80, 1), torch.ones(64)))

        def decoder(self, ids, attention):
            hidden = self.emb(ids)
            routed = self.router(hidden.flatten(0, 1)).reshape(*ids.shape, 80)
            return self.proj(hidden) + routed[..., :64] * 0.01

    cache = {
        'input_ids': torch.tensor([[1, 2, 3, 2, 4]]),
        'mask': torch.tensor([[False, True, False, True]]),
        'indices': torch.tensor([[[0, 1], [1, 2], [0, 3], [2, 4]]]),
        'probabilities': torch.tensor([[[0.4, 0.3], [0.35, 0.25], [0.3, 0.3], [0.4, 0.2]]]),
    }
    serial, paired = FlattenedRouter(), FlattenedRouter()
    paired.load_state_dict(serial.state_dict())
    results = []
    for model, batch_size, capture_budget in [(serial, 1, 0), (paired, 2, 1024**2)]:
        optimizer, _ = dust_optimizer(model, quant, RECIPE)
        results.append(dust_step(
            model, quant, cache, optimizer, RECIPE, seed=42, decoder=model.decoder,
            head=model.logits, token_chunk_size=2, credit_mode='causal_suffix',
            physical_draw_batch_size=batch_size, capture_memory_budget=capture_budget,
        ))
    assert results[0]['forward_count'] == results[1]['forward_count'] == 9
    assert [result['decoder_calls'] for result in results] == [9, 5]
    assert results[0]['activation_spool_bytes'] > 0
    assert results[1]['activation_spool_bytes'] == 0
    for actual, expected in zip(paired.parameters(), serial.parameters()):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
