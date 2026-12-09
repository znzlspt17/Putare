"""Expert ternary primitives adapted from OpenBonsai (Apache-2.0).

OpenBonsai revision 13dd7f32850921960de89a2268c9ac37717b81b3,
openbonsai/core/{gptq,hadamard,ternary}.py.
"""
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from .packing import pack_codes, unpack_codes, validate_expert_tensors


def rotate(x, signs, block, *, _validated_signs=False):
    # 2026-11-12: 부호와 정규화된 Hadamard를 함께 적용해 내적과 gradient를 보존한다.
    if block <= 0 or block & (block - 1) or x.shape[-1] % block:
        raise ValueError('width must be divisible by a power-of-two block')
    if signs.shape != (x.shape[-1],) or (not _validated_signs and not bool(((signs == 1) | (signs == -1)).all())):
        raise ValueError('signs must contain one +1 or -1 per input coordinate')
    shape = x.shape
    y = (x * signs.to(device=x.device, dtype=x.dtype)).reshape(-1, block)
    step = 1
    while step < block:
        pair = y.reshape(-1, block // (2 * step), 2, step)
        y = torch.stack((pair[:, :, 0] + pair[:, :, 1], pair[:, :, 0] - pair[:, :, 1]), dim=2).reshape(-1, block)
        step *= 2
    return (y / math.sqrt(block)).reshape(shape)


@torch.no_grad()
def gptq_ternary(weight, hessian, group=128, damp=0.01):
    # 2026-11-12: 실제 입력 Hessian의 역행렬로 열별 오차를 후속 열에 전파한다.
    if weight.ndim != 2 or hessian.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError('weight and Hessian dimensions do not match')
    if group <= 0 or weight.shape[1] % group or damp <= 0:
        raise ValueError('invalid group or damping')
    if not torch.isfinite(weight).all() or not torch.isfinite(hessian).all() or not (hessian.diag() > 0).any():
        raise ValueError('invalid or empty calibration Hessian')
    w = weight.float().clone()
    h = hessian.float().clone()
    dead = h.diag() == 0
    h[dead, dead] = 1
    w[:, dead] = 0
    h += damp * h.diag().mean() * torch.eye(h.shape[0], device=h.device)
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    codes = torch.zeros_like(w, dtype=torch.int8)
    scales = torch.zeros(w.shape[0], w.shape[1] // group, device=w.device)
    for start in range(0, w.shape[1], group):
        end = start + group
        part = w[:, start:end].clone()
        absolute = part.abs()
        mean = absolute.mean(1, keepdim=True)
        best_error = torch.full_like(mean, float('inf'))
        alpha = torch.zeros_like(mean)
        threshold = torch.zeros_like(mean)
        for ratio in (0.3 + 0.05 * i for i in range(19)):
            delta = mean * ratio
            mask = absolute > delta
            candidate = (absolute * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
            error = (absolute - candidate * mask).square().sum(1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            alpha = torch.where(better, candidate, alpha)
            threshold = torch.where(better, delta, threshold)
        errors = torch.zeros_like(part)
        local_inverse = inverse[start:end, start:end]
        for j in range(group):
            column = part[:, j]
            code = column.sign() * (column.abs() > threshold[:, 0])
            codes[:, start + j] = code.to(torch.int8)
            error = (column - code * alpha[:, 0]) / local_inverse[j, j]
            part[:, j:] -= error[:, None] * local_inverse[j, j:][None, :]
            errors[:, j] = error
        scales[:, start // group] = alpha[:, 0]
        w[:, end:] -= errors @ inverse[start:end, end:]
    return codes, scales


def _store_runtime_tensor(cache, name, tensor):
    stats = cache['_stats']
    field = 'current_' + name + '_bytes'
    previous = cache.get(name)
    size = tensor.numel() * tensor.element_size()
    previous_size = previous.numel() * previous.element_size() if previous is not None else 0
    if stats['current_cached_bytes'] - previous_size + size > stats['max_bytes']:
        # 2026-11-14: 캐시 예산이 찼으면 텐서를 이번 연산에서만 사용한다.
        # draw나 문맥은 바꾸지 않으며 실패한 캐시 등록은 계측으로 남긴다.
        stats['budget_misses'] += 1
        return
    stats[field] += size - previous_size
    cache[name] = tensor
    stats['current_cached_bytes'] = stats['current_codes_bytes'] + stats['current_weight_bytes']
    stats['peak_' + name + '_bytes'] = max(stats['peak_' + name + '_bytes'], stats[field])
    stats['peak_cached_bytes'] = max(stats['peak_cached_bytes'], stats['current_cached_bytes'])


def _clear_runtime_cache(cache):
    stats = cache['_stats']
    for name in ('codes', 'weight'):
        value = cache.get(name)
        if value is not None:
            stats['current_' + name + '_bytes'] -= value.numel() * value.element_size()
    stats['current_cached_bytes'] = stats['current_codes_bytes'] + stats['current_weight_bytes']
    cache.clear()
    cache['_stats'] = stats


class TernaryLinear(nn.Module):
    # 2026-11-12: 고정 코드와 기준 스케일만 저장하여 증류에서 scale만 학습한다.
    def __init__(self, codes, scales, signs, block):
        super().__init__()
        if codes.ndim != 2 or scales.ndim != 2 or codes.shape[0] != scales.shape[0] or codes.shape[1] % scales.shape[1]:
            raise ValueError('invalid codes or scales shape')
        if codes.device.type != 'meta' and (not bool(((codes >= -1) & (codes <= 1)).all()) or not torch.isfinite(scales).all()):
            raise ValueError('invalid ternary codes or scales')
        self.block = block
        self.group = codes.shape[1] // scales.shape[1]
        self.logical_shape = tuple(codes.shape)
        self.register_buffer('packed_codes', pack_codes(codes))
        self.register_buffer('s0', scales.float())
        self.register_buffer('signs', signs.to(torch.int8))
        self.log_mult = nn.Parameter(torch.zeros_like(self.s0))

    @property
    def codes(self):
        cache = self._runtime_cache()
        if cache is None:
            return unpack_codes(self.packed_codes, self.logical_shape)
        codes = cache.get('codes')
        if codes is None:
            codes = unpack_codes(self.packed_codes, self.logical_shape)
            _store_runtime_tensor(cache, 'codes', codes)
        return codes

    def _runtime_cache(self):
        cache = getattr(self, '_ternary_runtime_cache', None)
        if cache is None:
            return None
        if torch.is_grad_enabled():
            raise RuntimeError('ternary weight cache requires no_grad throughout its lifetime')
        def tensor_identity(tensor):
            try:
                version = tensor._version
            except RuntimeError:
                # inference tensor는 version counter가 없으므로 매번 새로 계산한다.
                version = object()
            return id(tensor), version, tensor.device, tensor.dtype, tuple(tensor.shape)
        key = (self.logical_shape, self.group, self.block,
               *(tensor_identity(t) for t in (self.packed_codes, self.s0, self.log_mult, self.signs)))
        if cache.get('identity') != key:
            _clear_runtime_cache(cache)
            cache['identity'] = key
        return cache

    def rotate_input(self, x):
        # 2026-11-14: 한 update에서 불변 signs 검사를 재사용해 GPU 동기화를 줄인다.
        cache = self._runtime_cache()
        return self._rotate_input_cached(x, cache)

    def _rotate_input_cached(self, x, cache):
        if cache is None:
            return rotate(x, self.signs, self.block)
        if not cache.get('signs_valid'):
            if not bool(((self.signs == 1) | (self.signs == -1)).all()):
                raise ValueError('signs must contain one +1 or -1 per input coordinate')
            cache['signs_valid'] = True
        return rotate(x, self.signs, self.block, _validated_signs=True)

    def forward(self, x):
        cache = self._runtime_cache()
        rotated = self._rotate_input_cached(x, cache)
        weight = cache.get('weight') if cache is not None else None
        if weight is None or weight.dtype != rotated.dtype or weight.device != rotated.device:
            codes = self.codes
            weight = (codes.reshape(codes.shape[0], -1, self.group).to(rotated.dtype)
                      * (self.s0 * self.log_mult.exp()).to(rotated.dtype).unsqueeze(-1)).reshape_as(codes)
            if cache is not None:
                # 2026-11-14: 같은 update 동안 scale은 고정되므로 복원한 BF16 가중치를 재사용한다.
                # dtype이 바뀌면 이전 가중치를 교체해 두 사본을 계속 보관하지 않는다.
                _store_runtime_tensor(cache, 'weight', weight)
        return F.linear(rotated, weight)


@contextmanager
def ternary_weight_cache(model, enabled=True, *, max_bytes=44 * 1024**3):
    """단일 forward-only update에서만 전문가 코드와 고정 가중치를 재사용한다."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError('cache max_bytes must be a non-negative integer')
    # 2026-11-14: 측정치는 캐시가 참조하는 텐서 바이트이며 전체 CUDA peak가 아니다.
    stats = {'current_codes_bytes': 0, 'current_weight_bytes': 0, 'current_cached_bytes': 0,
             'peak_codes_bytes': 0, 'peak_weight_bytes': 0, 'peak_cached_bytes': 0,
             'max_bytes': max_bytes, 'budget_misses': 0}
    if not enabled:
        yield stats
        return
    if torch.is_grad_enabled():
        raise RuntimeError('ternary weight cache requires no_grad')
    layers = [module for module in model.modules() if isinstance(module, TernaryLinear)]
    if any(getattr(module, '_ternary_runtime_cache', None) is not None for module in layers):
        raise RuntimeError('ternary weight cache is already active')
    try:
        for module in layers:
            module._ternary_runtime_cache = {'_stats': stats}
        yield stats
    finally:
        # 예외와 중단에서도 GPU tensor 참조를 제거하고 checkpoint에 캐시를 넣지 않는다.
        for module in layers:
            cache = getattr(module, '_ternary_runtime_cache', None)
            if cache is not None:
                _clear_runtime_cache(cache)
                module._ternary_runtime_cache = None


def _signs(width, seed):
    generator = torch.Generator(device='cpu').manual_seed(seed + width)
    return (torch.randint(0, 2, (width,), generator=generator, dtype=torch.int8) * 2 - 1)


def _quantize_weight(weight, inputs, signs, block, group, damp):
    # 2026-11-12: 모든 routed 블록을 순서대로 합산해 GPU에 블록과 Hessian만 유지한다.
    signs = signs.to(weight.device)
    hessian = torch.zeros((weight.shape[1], weight.shape[1]), device=weight.device, dtype=torch.float32)
    count = 0
    sample = None
    for chunk in inputs():
        x = chunk.to(weight.device)
        if not torch.isfinite(x).all():
            raise ValueError('expert has invalid routed calibration tokens')
        if not x.shape[0]:
            continue
        if sample is None:
            sample = x[:256].clone()
        rotated = rotate(x.float(), signs, block)
        hessian.add_(rotated.T @ rotated)
        count += x.shape[0]
    if not count:
        raise ValueError('expert has no valid routed calibration tokens')
    hessian.div_(count)
    rotated_weight = rotate(weight.float(), signs, block)
    codes, scales = gptq_ternary(rotated_weight, hessian, group, damp)
    linear = TernaryLinear(codes, scales, signs, block).to(weight.device)
    with torch.no_grad():
        expected = F.linear(sample, weight)
        actual = linear(sample)
        if not torch.isfinite(expected).all() or not torch.isfinite(actual).all():
            raise ValueError('non-finite expert output during quantization')
        denominator = expected.float().square().sum().clamp_min(1e-30)
        relative_mse = (actual.float() - expected.float()).square().sum() / denominator
    diag = hessian.diag()
    return linear, {'hessian_diag_min': float(diag.min()), 'hessian_diag_max': float(diag.max()),
                    'hessian_finite': bool(torch.isfinite(hessian).all()), 'relative_mse': float(relative_mse),
                    'routed_tokens': count}


def quantize_model(model, calibration_batches, checkpoint_dir, config, *, spool_dir=None):
    """Quantize one layer at a time using actual routed activation samples.

    Completed layers are reused only after input and checkpoint hash validation.
    """
    import hashlib
    import json
    import os
    import tempfile
    import uuid
    from pathlib import Path
    from safetensors.torch import load_file, save_file
    from .configuration_putare import PutareConfig
    from .modeling_putare import PutareForCausalLM, TernaryExpert, TernaryExperts, empty_experts
    from .artifacts import require_free_space, tensor_payload_bytes

    block = int(config.get('block_size', 256))
    group = int(config.get('group_size', 128))
    damp = float(config.get('damp', .01))
    seed = int(config.get('seed', 0))
    text_config = model.config
    width = text_config.hidden_size
    intermediate = text_config.moe_intermediate_size
    if block <= 0 or block & (block - 1) or group <= 0 or block % group or width % block:
        raise ValueError('invalid block, group, or hidden width')
    batches = list(calibration_batches)
    if not batches:
        raise ValueError('calibration batches are empty')
    padded = ((intermediate + block - 1) // block) * block
    device = next(model.parameters()).device
    model.eval()
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    spool_root = Path(spool_dir) if spool_dir is not None else path
    spool_root.mkdir(parents=True, exist_ok=True)
    # 2026-11-12: 모델과 보정 입력 및 설정이 바뀐 run의 결과를 재사용하지 않는다.
    digest = hashlib.sha256(json.dumps({'config': text_config.to_dict(), 'block': block,
                                       'group': group, 'damp': damp, 'seed': seed,
                                       'encoding': 'openbonsai_2bit_v1', 'statistics_strategy': 'disk_stream_fp32_hessian_v1', 'torch_version': torch.__version__, 'device': str(device),
                                       'cuda_version': torch.version.cuda},
                                      sort_keys=True, default=str).encode())
    def add_tensor(name, tensor):
        value = tensor.detach().cpu().contiguous()
        digest.update(f'{name}:{value.dtype}:{tuple(value.shape)}'.encode())
        digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
    for name, tensor in sorted(model.state_dict().items()):
        add_tensor(name, tensor)
    for name, tensor in sorted(model.named_buffers()):
        add_tensor(f'buffer:{name}', tensor)
    for batch_index, batch in enumerate(batches):
        for name, tensor in sorted(batch.items()):
            add_tensor(f'batch:{batch_index}:{name}', tensor)
    fingerprint = digest.hexdigest()
    def file_hash(filename):
        result = hashlib.sha256()
        with filename.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                result.update(chunk)
        return result.hexdigest()
    def atomic_json(filename, data):
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path, delete=False) as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, filename)
    run_file = path / 'quantization-run.json'
    if run_file.exists():
        if json.loads(run_file.read_text(encoding='utf-8')).get('fingerprint') != fingerprint:
            raise ValueError('quantization run fingerprint mismatch')
    else:
        if (path / 'quantization-report.json').exists() or list(path.glob('quantized-layer-*.json')):
            raise FileExistsError('unidentified existing quantization artifacts')
        atomic_json(run_file, {'fingerprint': fingerprint})
    # 2026-11-12: 정수 크기가 작은 fixture와 전문가 입력 수집에 동일한 eager dispatch를 사용한다.
    text_config._experts_implementation = 'eager'
    reports = []
    resumed_layers = []
    gap_seen = False
    from .progress import report
    for layer_index, layer in enumerate(model.model.layers):
        report('task_progress', layer=layer_index + 1, layers=len(model.model.layers))
        marker = path / f'quantized-layer-{layer_index:03d}.json'
        if marker.exists():
            if gap_seen:
                raise ValueError('completed layer checkpoint exists after a missing layer')
            record = json.loads(marker.read_text(encoding='utf-8'))
            if Path(record['file']).name != record['file']:
                raise ValueError(f'invalid checkpoint path for layer {layer_index}')
            filename = path / record['file']
            if record.get('fingerprint') != fingerprint or not filename.is_file() or file_hash(filename) != record['sha256']:
                raise ValueError(f'invalid completed checkpoint for layer {layer_index}')
            restored = empty_experts(text_config, block, group).to(device)
            saved = load_file(str(filename), device='cpu')
            # 2026-11-12: PyTorch의 암묵적 dtype 변환 전에 저장 원본의 타입과 코드를 검증한다.
            for name, module in restored.named_modules():
                if isinstance(module, TernaryLinear):
                    validate_expert_tensors({key: saved[f'{name}.{key}'] for key in ('packed_codes', 's0', 'log_mult', 'signs')}, module.logical_shape, module.group)
            restored.load_state_dict(saved, strict=True)
            for module in restored.modules():
                if isinstance(module, TernaryLinear):
                    _ = module.codes
            layer.experts = restored
            reports.append(record['report'])
            resumed_layers.append(layer_index)
            continue
        gap_seen = True
        expert_module = layer.experts
        # 2026-11-12: 하나의 layer만 디스크에 spool해 전체 routed activation이 RAM에 쌓이지 않게 한다.
        with tempfile.TemporaryDirectory(prefix=f'.activation-layer-{layer_index:03d}-', dir=spool_root) as spool:
            spool_path = Path(spool)
            samples = [[] for _ in range(text_config.num_experts)]
            counts = [0] * text_config.num_experts
            spool_bytes = 0
            spool_bytes_read = 0
            current_mask = None

            def capture(_module, args):
                nonlocal spool_bytes
                hidden, indices = args[0], args[1]
                mask = current_mask.reshape(-1).bool() if current_mask is not None else None
                if mask is not None and mask.numel() != hidden.shape[0]:
                    raise ValueError('attention mask does not match routed tokens')
                for expert_id in range(text_config.num_experts):
                    selected = (indices == expert_id).any(dim=-1)
                    if mask is not None:
                        selected &= mask.to(selected.device)
                    if selected.any():
                        chunk = hidden[selected].detach().cpu()
                        filename = spool_path / f'{expert_id:04d}-{len(samples[expert_id]):08d}.pt'
                        require_free_space(spool_path, chunk.numel() * chunk.element_size() + 2 * 1024 * 1024, context='expert activation spool')
                        torch.save(chunk, filename)
                        spool_bytes += filename.stat().st_size
                        counts[expert_id] += chunk.shape[0]
                        samples[expert_id].append(filename)

            hook = expert_module.register_forward_pre_hook(capture)
            try:
                with torch.no_grad():
                    for batch in batches:
                        current_mask = batch.get('attention_mask')
                        model.model(**{name: value.to(device) for name, value in batch.items()}, use_cache=False)
            except (OSError, RuntimeError) as exc:
                if isinstance(exc, OSError) or 'file' in str(exc).lower() or 'space' in str(exc).lower():
                    atomic_json(path / 'quantization-report.json', {'status': 'spool_failed', 'layer': layer_index,
                                'spool_bytes_written': spool_bytes, 'error': str(exc), 'completed_layers': reports})
                raise
            finally:
                hook.remove()
            if not all(counts):
                failed = {'status': 'insufficient_calibration', 'layer': layer_index,
                          'expert_sample_counts': counts, 'completed_layers': reports}
                atomic_json(path / 'quantization-report.json', failed)
                raise ValueError(f'layer {layer_index} has experts without routed calibration tokens: {counts}')
            experts, layer_reports = [], []
            for expert_id, token_files in enumerate(samples):
                report('task_progress', layer=layer_index + 1, layers=len(model.model.layers), expert=expert_id + 1, experts=len(samples), projection='gate_up')
                def input_blocks():
                    nonlocal spool_bytes_read
                    for filename in token_files:
                        spool_bytes_read += filename.stat().st_size
                        yield torch.load(filename, map_location='cpu', weights_only=True).to(device)
                original_gate_up = expert_module.gate_up_proj[expert_id].detach()
                gate, up = original_gate_up.chunk(2, dim=0)
                pad_rows = padded - intermediate
                padded_gate_up = torch.cat((F.pad(gate, (0, 0, 0, pad_rows)),
                                            F.pad(up, (0, 0, 0, pad_rows))), dim=0)
                down_weight = F.pad(expert_module.down_proj[expert_id].detach(), (0, pad_rows))
                # 2026-11-12: 작은 probe로 원래 기저에서 padding의 함수 보존을 검증한다.
                with torch.no_grad():
                    probe = next(input_blocks())[:256]
                    base_gate, base_up = F.linear(probe, original_gate_up).chunk(2, dim=-1)
                    expected = F.linear(expert_module.act_fn(base_gate) * base_up, expert_module.down_proj[expert_id])
                    pad_gate, pad_up = F.linear(probe, padded_gate_up).chunk(2, dim=-1)
                    padded_output = F.linear(expert_module.act_fn(pad_gate) * pad_up, down_weight)
                    padding_error = float((padded_output.float() - expected.float()).abs().max())
                    if not torch.allclose(padded_output.float(), expected.float(), atol=0.01, rtol=0.01):
                        raise ValueError(f'layer {layer_index} expert {expert_id} padding changes output')
                quant_gate_up, gate_stats = _quantize_weight(padded_gate_up, input_blocks, _signs(width, seed), block, group, damp)
                def down_blocks():
                    for x in input_blocks():
                        q_gate, q_up = quant_gate_up(x).chunk(2, dim=-1)
                        yield expert_module.act_fn(q_gate) * q_up
                report('task_progress', layer=layer_index + 1, layers=len(model.model.layers), expert=expert_id + 1, experts=len(samples), projection='down')
                with torch.no_grad():
                    quant_down, down_stats = _quantize_weight(down_weight, down_blocks, _signs(padded, seed), block, group, damp)
                experts.append(TernaryExpert(quant_gate_up, quant_down, intermediate, text_config.hidden_activation))
                layer_reports.append({'expert': expert_id, 'routed_tokens': counts[expert_id],
                                      'padding_max_abs_error': padding_error, 'gate_up': gate_stats, 'down': down_stats})
        layer.experts = TernaryExperts(experts)
        layer_report = {'layer': layer_index, 'experts': layer_reports, 'spool_bytes_written': spool_bytes,
                        'spool_bytes_read': spool_bytes_read, 'statistics_strategy': 'disk_stream_fp32_hessian_v1'}
        reports.append(layer_report)
        # 2026-11-12: 완료 표식은 safetensors 쓰기와 hash 검증 이후에만 원자적으로 기록한다.
        checkpoint = path / f'quantized-layer-{layer_index:03d}-{uuid.uuid4().hex}.safetensors'
        require_free_space(path, tensor_payload_bytes(layer.experts.state_dict()) + 2 * 1024 * 1024, context='quantized expert checkpoint')
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in layer.experts.state_dict().items()}, str(checkpoint))
        with checkpoint.open('r+b') as stream:
            os.fsync(stream.fileno())
        atomic_json(marker, {'fingerprint': fingerprint, 'file': checkpoint.name,
                             'sha256': file_hash(checkpoint), 'report': layer_report})
    for param in model.parameters():
        param.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, TernaryLinear):
            module.log_mult.requires_grad_(True)
    wrapped_config = PutareConfig(text_config=text_config.to_dict(), block_size=block, group_size=group,
                                  tie_word_embeddings=text_config.tie_word_embeddings, code_encoding='openbonsai_2bit_v1')
    wrapped = PutareForCausalLM(wrapped_config, base_model=model)
    report = {'layers': reports, 'block_size': block, 'group_size': group, 'damp': damp, 'seed': seed,
              'resumed_layers': resumed_layers, 'statistics_strategy': 'disk_stream_fp32_hessian_v1',
              'spool_storage': 'configured_ephemeral' if spool_dir is not None else 'run_storage',
              'statistics_note': 'FP32 chunk accumulation order can differ from dense matrix multiplication; spool uses configured activation storage'}
    atomic_json(path / 'quantization-report.json', report)
    return wrapped, report
