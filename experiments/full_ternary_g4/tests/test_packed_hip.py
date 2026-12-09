import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packed_hip


def test_validate_group64_contract_and_reserved_codes():
    x = torch.randn(3, 64)
    codes = torch.zeros((5, 16), dtype=torch.uint8)
    scales = torch.ones((5, 1), dtype=torch.float32)
    multipliers = torch.zeros_like(scales)
    assert packed_hip.validate(x, codes, scales, multipliers) == (3, 5, 64)
    codes[2, 3] = 3
    with pytest.raises(ValueError, match='reserved'):
        packed_hip.validate(x, codes, scales, multipliers)
    codes[2, 3] = 0
    with pytest.raises(ValueError, match='shape'):
        packed_hip.validate(x, codes, scales[:, :0], multipliers)


def test_inference_tensors_without_version_are_checked_each_time():
    with torch.inference_mode():
        x = torch.randn(1, 64)
        codes = torch.zeros((2, 16), dtype=torch.uint8)
        scales = torch.ones((2, 1))
        log_mult = torch.zeros_like(scales)
        assert packed_hip.validate(x, codes, scales, log_mult) == (1, 2, 64)
        codes[0, 0] = 3
        with pytest.raises(ValueError, match='reserved'):
            packed_hip.validate(x, codes, scales, log_mult)


def test_group128_accepts_flat_expert_format():
    x = torch.randn(2, 256)
    codes = torch.zeros(3 * 256 // 4, dtype=torch.uint8)
    scales = torch.ones((3, 2))
    assert packed_hip.validate(x, codes, scales, torch.zeros_like(scales), group=128) == (2, 3, 256)


def test_effective_scale_preparation_preserves_fp32_and_reference_bf16_rounding():
    base = torch.tensor([[0.42, 0.68]], dtype=torch.float32)
    log_mult = torch.tensor([[0.14, -0.11]], dtype=torch.float32)
    expected = base * log_mult.exp()
    torch.testing.assert_close(packed_hip.prepare_scales(base, log_mult), expected)
    torch.testing.assert_close(packed_hip.prepare_scales(base, log_mult, arithmetic='bf16_reference'),
                               expected.bfloat16().float())


def test_wmma_mode_keeps_fp32_scale_contract():
    x = torch.randn(17, 128)
    codes = torch.zeros((19, 32), dtype=torch.uint8)
    scales = torch.rand((19, 2), dtype=torch.float32)
    multipliers = torch.randn_like(scales)
    assert packed_hip.validate(x, codes, scales, multipliers, arithmetic='wmma_bf16') == (17, 19, 128)
    torch.testing.assert_close(packed_hip.prepare_scales(scales, multipliers, arithmetic='wmma_bf16'),
                               scales * multipliers.exp())
    assert packed_hip.validate(x, codes, scales, multipliers, arithmetic='wmma_fp32') == (17, 19, 128)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='ROCm GPU required')
def test_hip_matches_direct_ternary_reference_on_current_stream():
    from quant import PackedTernary

    for tokens, rows, width in [(1, 3, 64), (5, 19, 128), (9, 7, 192)]:
        torch.manual_seed(120 + rows)
        codes = torch.randint(-1, 2, (rows, width), device='cuda', dtype=torch.int8)
        s0 = torch.rand(rows, width // 64, device='cuda', dtype=torch.float32)
        packed = PackedTernary(codes, s0, torch.ones(width, device='cuda', dtype=torch.int8))
        packed.log_mult.data.copy_(torch.randn_like(s0) * 0.1)
        x = torch.randn(tokens, width, device='cuda', dtype=torch.float32)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.no_grad():
            got = packed_hip.linear(x, packed.packed_codes, packed.s0, packed.log_mult)
            reference = x @ packed._rows(slice(None), torch.float32).T
        stream.synchronize()
        torch.testing.assert_close(got, reference, rtol=3e-4, atol=3e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='ROCm GPU required')
def test_group128_expert_bf16_reference():
    from experiments.expert80_ternary.putare_ternary.quantization import TernaryLinear

    torch.manual_seed(29)
    values = torch.randint(-1, 2, (11, 256), device='cuda', dtype=torch.int8)
    scales = torch.rand((11, 2), device='cuda', dtype=torch.float32)
    module = TernaryLinear(values, scales, torch.ones(256, dtype=torch.int8, device='cuda'), 256)
    x = torch.randn((5, 256), device='cuda').bfloat16()
    with torch.no_grad():
        got = packed_hip.linear(x, module.packed_codes, module.s0, module.log_mult,
                                group=128, arithmetic='bf16_reference')
        weight = values.bfloat16().reshape(11, 2, 128) * scales.bfloat16().unsqueeze(-1)
        expected = x @ weight.reshape(11, 256).T
    torch.testing.assert_close(got.float(), expected.float(), rtol=0.015, atol=0.05)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='ROCm GPU required')
def test_wmma_matches_bf16_activations_with_fp32_group_scales():
    from quant import PackedTernary

    for tokens, rows, width in [(1, 3, 64), (17, 19, 128), (31, 29, 192)]:
        torch.manual_seed(90 + rows)
        values = torch.randint(-1, 2, (rows, width), device='cuda', dtype=torch.int8)
        scales = torch.rand(rows, width // 64, device='cuda', dtype=torch.float32)
        module = PackedTernary(values, scales, torch.ones(width, device='cuda', dtype=torch.int8))
        module.log_mult.data.copy_(torch.randn_like(scales) * 0.1)
        x = torch.randn(tokens, width, device='cuda', dtype=torch.float32)
        with torch.no_grad():
            got = packed_hip.linear(x, module.packed_codes, module.s0, module.log_mult,
                                    arithmetic='wmma_bf16')
            effective = module.s0 * module.log_mult.exp()
            weight = values.float().reshape(rows, width // 64, 64) * effective.unsqueeze(-1)
            expected = x.bfloat16().float() @ weight.reshape(rows, width).T
        torch.testing.assert_close(got, expected, rtol=3e-4, atol=3e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason='ROCm GPU required')
def test_wmma_fp32_split_activations_track_fp32_reference():
    from quant import PackedTernary

    torch.manual_seed(237)
    values = torch.randint(-1, 2, (19, 128), device='cuda', dtype=torch.int8)
    scales = torch.rand(19, 2, device='cuda', dtype=torch.float32)
    module = PackedTernary(values, scales, torch.ones(128, device='cuda', dtype=torch.int8))
    x = torch.randn(17, 128, device='cuda', dtype=torch.float32)
    with torch.no_grad():
        got = packed_hip.linear(x, module.packed_codes, module.s0, module.log_mult,
                                arithmetic='wmma_fp32')
        weight = values.float().reshape(19, 2, 64) * scales.unsqueeze(-1)
        expected = x @ weight.reshape(19, 128).T
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)
