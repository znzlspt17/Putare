"""Small, explicit runtime gate before downloading the production checkpoint."""
import tempfile

import torch
from torch.nn import functional as F
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from .modeling_putare import TernaryExpert
from .quantization import TernaryLinear, quantize_model


@torch.no_grad()
def _dust_forward_smoke(device, layers, experts):
    # 2026-11-13: 전체 다운로드 전에 라우팅과 실제 scale 갱신 경로를 장치에서 검증한다.
    from .dust import dust_step
    from .sequence import decoder_hidden
    from .training import dust_teacher_cache
    config = Gemma4TextConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                              num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, global_head_dim=8, hidden_size_per_layer_input=0,
                              enable_moe_block=True, num_experts=experts, top_k_experts=experts,
                              moe_intermediate_size=8)
    config._experts_implementation = 'eager'
    teacher = Gemma4ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
    tokens = torch.tensor([[1, 2, 3, 4]], device=device)
    mask = torch.ones_like(tokens)
    loss_mask = torch.tensor([[0, 1, 1, 1]], device=device)
    cache = dust_teacher_cache(teacher, decoder_hidden(teacher, tokens, mask), tokens, mask, loss_mask, 4, 2)
    cache = {key: value.to(device) for key, value in cache.items()}
    cache.update(input_ids=tokens, attention_mask=mask)
    with tempfile.TemporaryDirectory() as path:
        student, _ = quantize_model(teacher, [{'input_ids': tokens}], path,
                                    {'block_size': 4, 'group_size': 4, 'seed': 1})
        recipe = {'draws': {'gate_up': [2] * layers, 'down': [2] * layers},
                  'nrep': 2, 'sigma': .2, 'lr': .01, 'momentum': .95}
        result = dust_step(student, cache, recipe, token_chunk_size=2)
        return bool(torch.isfinite(torch.tensor(result['loss'])) and
                    all(torch.isfinite(p).all() for n, p in student.named_parameters() if n.endswith('log_mult')))


def runtime_smoke(device, forward_only=False):
    # 2026-11-12: 실제 전문가 폭에서 BF16 회전 및 선형 연산의 장치별 수치와 gradient를 확인한다.
    device = torch.device(device)
    generator = torch.Generator(device='cpu').manual_seed(20261112)
    hidden, logical, padded, block, group = 2816, 704, 768, 256, 128
    def make_linear(rows, cols):
        codes = torch.randint(-1, 2, (rows, cols), generator=generator, dtype=torch.int8)
        scales = torch.full((rows, cols // group), .01)
        signs = torch.randint(0, 2, (cols,), generator=generator, dtype=torch.int8) * 2 - 1
        return TernaryLinear(codes, scales, signs, block).to(device)
    gate_up = make_linear(2 * padded, hidden)
    from .packing import pack_codes
    gate_codes = gate_up.codes
    gate_codes[logical:padded] = 0
    gate_codes[padded + logical:2 * padded] = 0
    gate_up.packed_codes.copy_(pack_codes(gate_codes))
    expert = TernaryExpert(gate_up, make_linear(hidden, padded), logical, 'gelu_pytorch_tanh').to(device)
    sample = torch.randn((2, hidden), generator=generator).to(device)
    # 2026-11-12: 704개 gate와 up을 각각 확장해야 비양자화 원래 함수가 유지된다.
    dense_gate_up = (torch.randn((2 * logical, hidden), generator=generator) * .01).to(device, torch.bfloat16)
    dense_down = (torch.randn((hidden, logical), generator=generator) * .01).to(device, torch.bfloat16)
    sample_bf16 = sample.to(torch.bfloat16)
    with torch.no_grad():
        gate, up = F.linear(sample_bf16, dense_gate_up).chunk(2, dim=-1)
        dense_output = F.linear(F.gelu(gate, approximate='tanh') * up, dense_down)
        padded_weight = torch.cat((F.pad(dense_gate_up[:logical], (0, 0, 0, padded - logical)),
                                   F.pad(dense_gate_up[logical:], (0, 0, 0, padded - logical))))
        gate, up = F.linear(sample_bf16, padded_weight).chunk(2, dim=-1)
        padded_output = F.linear(F.gelu(gate, approximate='tanh') * up,
                                 F.pad(dense_down, (0, padded - logical)))
        padding_error = float((dense_output.float() - padded_output.float()).abs().max())
        padding_allowed = max(.001, .01 * float(dense_output.float().abs().max()))
        if not torch.isfinite(padded_output).all() or padding_error > padding_allowed:
            raise RuntimeError(f'production padding error {padding_error} exceeds {padding_allowed}')
    del dense_gate_up, dense_down, padded_weight, dense_output, padded_output
    with torch.no_grad():
        reference = expert(sample.float())
        actual = expert(sample.to(torch.bfloat16)).float()
    max_abs = float((actual - reference).abs().max())
    allowed = max(.02, .05 * float(reference.abs().max()))
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all() or max_abs > allowed:
        raise RuntimeError(f'production geometry BF16 error {max_abs} exceeds {allowed}')
    code_before = expert.gate_up.codes.clone()
    if not forward_only:
        expert(sample.to(torch.bfloat16)).float().square().mean().backward()
        gradient = expert.gate_up.log_mult.grad
        if gradient is None or not torch.isfinite(gradient).all() or not gradient.abs().any():
            raise RuntimeError('production geometry scale gradient is absent or invalid')
    frozen = torch.equal(code_before, expert.gate_up.codes)
    if not frozen:
        raise RuntimeError('ternary codes changed during backward')
    # 2026-11-12: 전체 모델 다운로드 전에 작은 Gemma layer의 dispatch와 학습 경로를 검증한다.
    config = Gemma4TextConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                              num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, global_head_dim=8, hidden_size_per_layer_input=0,
                              enable_moe_block=True, num_experts=2, top_k_experts=2,
                              moe_intermediate_size=8)
    model = Gemma4ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
    with tempfile.TemporaryDirectory() as path:
        model, _ = quantize_model(model, [{'input_ids': torch.tensor([[1, 2, 3, 4]])}], path,
                                  {'block_size': 4, 'group_size': 4, 'seed': 1})
        if forward_only:
            with torch.no_grad():
                tiny_finite = bool(torch.isfinite(model(torch.tensor([[1, 2, 3]], device=device), use_cache=False).logits).all())
        else:
            model(torch.tensor([[1, 2, 3]], device=device), use_cache=False).logits.float().square().mean().backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            tiny_finite = bool(gradients and any(g is not None for g in gradients)
                               and all(g is None or torch.isfinite(g).all() for g in gradients))
        if not tiny_finite:
            raise RuntimeError('tiny Gemma scale gradients are absent or invalid')
    dust_smoke = {}
    if forward_only:
        dust_smoke['tiny_one_layer_dust_update_finite'] = _dust_forward_smoke(device, 1, 1)
        dust_smoke['tiny_two_layer_dust_update_finite'] = _dust_forward_smoke(device, 2, 2)
        if not all(dust_smoke.values()):
            raise RuntimeError('forward-only Dust scale update smoke failed')
    return {'device': str(device), 'logical_intermediate': logical, 'padded_intermediate': padded,
            'max_abs_error': max_abs, 'allowed_abs_error': allowed, 'code_frozen': frozen,
            'tiny_forward_finite' if forward_only else 'tiny_gradient_finite': tiny_finite, 'padding_max_abs_error': padding_error,
            'padding_allowed_abs_error': padding_allowed, **dust_smoke}
