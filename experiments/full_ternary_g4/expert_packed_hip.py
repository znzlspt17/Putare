"""Temporarily dispatch frozen G128 routed experts through packed HIP."""

from contextlib import contextmanager
import sys
from types import MethodType

import torch


def _expert_types():
    try:
        from putare_ternary.quantization import TernaryLinear
    except ModuleNotFoundError as exc:
        if exc.name != 'putare_ternary':
            raise
        from experiments.expert80_ternary.putare_ternary.quantization import TernaryLinear
    types = [TernaryLinear]
    for name in ('putare_ternary.quantization', 'experiments.expert80_ternary.putare_ternary.quantization'):
        cls = getattr(sys.modules.get(name), 'TernaryLinear', None)
        if isinstance(cls, type) and cls not in types:
            types.append(cls)
    return tuple(types)


def _versions(module):
    result = []
    for name in ('packed_codes', 's0', 'log_mult', 'signs'):
        tensor = getattr(module, name)
        try:
            version = tensor._version
        except RuntimeError:
            version = None
        result.append((id(tensor), version, tensor.device, tensor.dtype, tuple(tensor.shape)))
    return tuple(result)


def _validate_expert(module, allow_cpu):
    rows, width = module.logical_shape
    if module.group != 128 or module.block != 256 or rows <= 0 or width <= 0 or width % 256:
        raise ValueError('expert requires G128 group and Hadamard block 256')
    expected = {'packed_codes': (torch.uint8, ((rows * width + 3) // 4,)),
                's0': (torch.float32, (rows, width // 128)),
                'log_mult': (torch.float32, (rows, width // 128)),
                'signs': (torch.int8, (width,))}
    device = module.packed_codes.device
    for name, (dtype, shape) in expected.items():
        tensor = getattr(module, name)
        if tensor.dtype != dtype or tuple(tensor.shape) != shape or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f'invalid packed expert tensor: {name}')
    if not allow_cpu and (not torch.version.hip or device.type != 'cuda'):
        raise ValueError('packed expert dispatch requires a ROCm GPU')


@contextmanager
def packed_experts(model, *, _operator=None, _allow_cpu=False):
    """기존 expert 텐서를 유지하면서 Dust 호출의 선형 연산만 일시 변경한다."""
    if torch.is_grad_enabled() or model.training:
        raise RuntimeError('packed expert dispatch requires eval and no_grad')
    if _allow_cpu and _operator is None:
        raise ValueError('CPU expert dispatch is allowed only with an explicit test operator')
    expert_types = _expert_types()
    modules = [module for module in model.modules() if isinstance(module, expert_types)]
    if not modules:
        raise ValueError('no Putare ternary experts found')
    if any('_packed_hip_expert_active' in module.__dict__ for module in modules):
        raise RuntimeError('packed expert dispatch is already active')
    for module in modules:
        _validate_expert(module, _allow_cpu)
        if any(item[1] is None for item in _versions(module)):
            raise ValueError('packed expert tensors require version tracking during Dust')
    if len({module.signs.device for module in modules}) != 1:
        raise ValueError('all packed experts must be on the same device')
    signs = torch.cat([module.signs for module in modules])
    if not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError('expert signs must contain +1 or -1')
    if _operator is None:
        import packed_hip
        operator = packed_hip.linear
    else:
        operator = _operator

    originals = []
    try:
        for module in modules:
            original = module.__dict__.get('forward')
            originals.append((module, 'forward' in module.__dict__, original))
            initial = _versions(module)
            scale_cache = {}
            rotate = getattr(sys.modules[type(module).__module__], 'rotate')

            def forward(self, x, *, _initial=initial, _cache=scale_cache, _rotate=rotate):
                if torch.is_grad_enabled() or self.training:
                    raise RuntimeError('packed expert dispatch requires eval and no_grad')
                current = _versions(self)
                if current != _initial:
                    raise RuntimeError('fixed expert tensors changed during Dust')
                if x.ndim == 0 or x.shape[-1] != self.logical_shape[1] or x.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError('packed expert input requires BF16 or FP32 and matching width')
                if x.device != self.packed_codes.device or (not _allow_cpu and (not x.is_cuda or not torch.version.hip)):
                    raise ValueError('packed expert input requires the expert ROCm device')
                if x.numel() == 0:
                    return x.new_empty((*x.shape[:-1], self.logical_shape[0]))
                rotated = _rotate(x, self.signs, self.block, _validated_signs=True)
                flat = rotated.reshape(-1, self.logical_shape[1]).contiguous()
                arithmetic = 'bf16_reference' if rotated.dtype == torch.bfloat16 else 'fp32'
                versions = current[1:3]
                cacheable = all(item[1] is not None for item in versions)
                stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None
                key = (versions, arithmetic, stream)
                if not cacheable or key not in _cache:
                    scale = self.s0 * self.log_mult.exp()
                    if arithmetic == 'bf16_reference':
                        scale = scale.bfloat16().float()
                    _cache.clear()
                    if cacheable:
                        _cache[key] = scale
                else:
                    scale = _cache[key]
                out = operator(flat, self.packed_codes, self.s0, self.log_mult, group=128,
                               arithmetic=arithmetic, effective_scales=scale)
                if out.shape != (flat.shape[0], self.logical_shape[0]) or out.dtype != x.dtype or out.device != x.device:
                    raise ValueError('packed expert result shape, dtype or device mismatch')
                return out.reshape(*x.shape[:-1], self.logical_shape[0])

            module.forward = MethodType(forward, module)
            module._packed_hip_expert_active = True
        yield model
    finally:
        for module, had_forward, original in reversed(originals):
            if had_forward:
                module.forward = original
            else:
                del module.forward
            del module._packed_hip_expert_active


@contextmanager
def packed_grouped_experts(model, *, _operator=None, _allow_cpu=False, _experts_type=None):
    """라우팅 그룹을 모아 expert별 실제 행 수에 따라 G128 연산을 선택한다."""
    if _allow_cpu and _operator is None:
        raise ValueError('CPU expert dispatch is allowed only with an explicit test operator')
    if _operator is None:
        import packed_hip
        operator = packed_hip.linear
    else:
        operator = _operator
    try:
        from reference_dispatch import reference_dispatch
    except ModuleNotFoundError as exc:
        if exc.name != 'reference_dispatch':
            raise
        from experiments.full_ternary_g4.reference_dispatch import reference_dispatch

    def grouped_operator(rotated, codes, s0, log_mult, *, group, arithmetic, effective_scales):
        if arithmetic == 'bf16_reference' and rotated.shape[0] >= 32:
            return operator(rotated.float(), codes, s0, log_mult, group=group,
                            arithmetic='wmma_bf16', effective_scales=effective_scales).bfloat16()
        return operator(rotated, codes, s0, log_mult, group=group,
                        arithmetic=arithmetic, effective_scales=effective_scales)

    with reference_dispatch(model, experts_type=_experts_type):
        with packed_experts(model, _operator=grouped_operator, _allow_cpu=_allow_cpu):
            yield model
