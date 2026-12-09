from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import Cache, DynamicLayer, DynamicSlidingWindowLayer

from tools.putare_lcb_q8_cache import make_q8_cache, q8_quantize, q8_dequantize, cache_storage_bytes, capacity_probe


def test_q8_0_uses_f32_scale_for_rounding_and_fp16_for_storage():
    x = torch.tensor([[-127.0, -1.5, -0.5, 0.5, 1.5, 127.0] + [0.0] * 26])
    quantized, scale = q8_quantize(x)
    assert scale.dtype == torch.float16
    assert quantized.dtype == torch.int8
    assert quantized[0, :6].tolist() == [-127, -2, -1, 1, 2, 127]
    assert torch.equal(q8_dequantize(quantized, scale, torch.float32), quantized.float())


def test_q8_0_rounding_does_not_round_up_just_below_half():
    below_half = torch.nextafter(torch.tensor(0.5), torch.tensor(0.0)).item()
    x = torch.tensor([[127.0, below_half, -below_half] + [0.0] * 29])
    codes, _ = q8_quantize(x)
    assert codes[0, :3].tolist() == [127, 0, 0]


def test_q8_0_zero_nonfinite_and_non_grouped_width():
    q, d = q8_quantize(torch.zeros(1, 32))
    assert not q.any() and not d.any()
    with pytest.raises(ValueError):
        q8_quantize(torch.ones(1, 33))
    with pytest.raises(ValueError):
        q8_quantize(torch.full((1, 32), float('nan')))


def test_q8_0_rejects_finite_bfloat16_values_whose_scale_overflows_fp16():
    values = torch.full((1, 32), 1e20, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='scale'):
        q8_quantize(values)


def test_hybrid_cache_matches_dynamic_cache_masks_and_quantized_values():
    config = SimpleNamespace(layer_types=['sliding_attention', 'full_attention'],
                             sliding_window=4, num_hidden_layers=2,
                             get_text_config=lambda decoder=True: config)
    cache = make_q8_cache(config)
    dynamic = Cache(layers=[DynamicSlidingWindowLayer(sliding_window=4), DynamicLayer()])
    for size in [3, 2, 1, 5]:
        for layer in range(2):
            assert cache.get_mask_sizes(size, layer) == dynamic.get_mask_sizes(size, layer)
            key = torch.arange(size * 32, dtype=torch.float32).reshape(1, 1, size, 32) / 8
            value = -key
            out_k, out_v = cache.update(key, value, layer)
            ref_k, ref_v = dynamic.update(key, value, layer)
            assert out_k.shape == ref_k.shape and out_v.shape == ref_v.shape
            torch.testing.assert_close(out_k, ref_k, atol=0.09, rtol=0.02)
            torch.testing.assert_close(out_v, ref_v, atol=0.09, rtol=0.02)
            assert cache.get_seq_length(layer) == dynamic.get_seq_length(layer)
    assert cache.layers[0].keys.shape[-2] == 3
    assert cache.layers[1].keys.shape[-2] == 11
    assert cache.layers[0].keys.dtype == torch.int8
    assert cache.layers[0].key_scales.dtype == torch.float16
    assert cache_storage_bytes(cache) > 0


def test_reject_invalid_or_unsupported_cache_config():
    with pytest.raises(ValueError):
        make_q8_cache(SimpleNamespace(layer_types=['linear_attention'], num_hidden_layers=1))


def test_capacity_probe_allocates_q8_cache_and_performs_attention_update():
    per_layer = [SimpleNamespace(num_key_value_heads=1, head_dim=32) for _ in range(2)]
    config = SimpleNamespace(layer_types=['sliding_attention', 'full_attention'],
                             sliding_window=4, num_hidden_layers=2, per_layer_config=per_layer)
    report = capacity_probe(config, device='cpu', max_context=12)
    assert report['context'] == 12
    assert report['layers'] == 2
    assert report['q8_storage_bytes'] == 2 * (3 + 12) * 34
    assert report['update_completed'] is True


def test_tiny_gemma4_incremental_generation_uses_hybrid_q8_cache():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    torch.manual_seed(1)
    config = Gemma4TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, global_head_dim=32,
        sliding_window=4, layer_types=['sliding_attention', 'full_attention'],
        vocab_size_per_layer_input=64, hidden_size_per_layer_input=0,
        max_position_embeddings=64,
    )
    model = Gemma4ForCausalLM(config).eval()
    cache = make_q8_cache(config)
    with torch.inference_mode():
        for chunk in ([1, 2, 3], [4, 5], [6], [7], [8]):
            out = model(input_ids=torch.tensor([chunk]), past_key_values=cache, use_cache=True)
            assert torch.isfinite(out.logits).all()
    assert cache.get_seq_length() == 8
    assert cache.layers[0].keys.shape[-2] == 3
    assert cache.layers[1].keys.shape[-2] == 8
    cache = make_q8_cache(config)
    with torch.inference_mode():
        tokens = model.generate(
            input_ids=torch.tensor([[1, 2, 3]]), past_key_values=cache,
            do_sample=True, temperature=1.0, top_p=0.95, top_k=5,
            max_new_tokens=3, eos_token_id=None,
        )
    assert tokens.shape == (1, 6)
    assert cache.get_seq_length() == 5
