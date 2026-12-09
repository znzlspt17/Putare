"""OpenBonsai compatible row-major ternary code packing."""
import math
import torch


def pack_codes(codes):
    # 2026-11-12: 4개 코드를 하위 비트부터 저장해 OpenBonsai 파일과 호환한다.
    if codes.device.type == 'meta':
        return torch.empty((math.ceil(codes.numel() / 4),), dtype=torch.uint8, device=codes.device)
    if not bool(((codes == 0) | (codes == 1) | (codes == -1)).all()):
        raise ValueError('invalid ternary codes')
    flat = codes.reshape(-1)
    mapped = torch.where(flat == -1, 2, flat).to(torch.uint8)
    padding = (-flat.numel()) % 4
    if padding:
        mapped = torch.cat((mapped, torch.zeros(padding, dtype=torch.uint8, device=codes.device)))
    mapped = mapped.reshape(-1, 4)
    return mapped[:, 0] | (mapped[:, 1] << 2) | (mapped[:, 2] << 4) | (mapped[:, 3] << 6)


def unpack_codes(packed, shape):
    # 2026-11-12: 예약 코드와 padding 손상은 잘못된 가중치로 실행하기 전에 거부한다.
    shape = tuple(shape)
    if not shape or any(not isinstance(n, int) or n <= 0 for n in shape):
        raise ValueError('invalid logical shape')
    count = math.prod(shape)
    if packed.dtype != torch.uint8 or packed.ndim != 1 or packed.numel() != (count + 3) // 4:
        raise ValueError('invalid packed code shape or dtype')
    if packed.device.type == 'meta':
        return torch.empty(shape, dtype=torch.int8, device=packed.device)
    values = torch.stack(tuple((packed >> shift) & 3 for shift in (0, 2, 4, 6)), dim=1).reshape(-1)
    if bool((values[:count] == 3).any()) or bool((values[count:] != 0).any()):
        raise ValueError('invalid packed code or padding')
    values = values[:count].to(torch.int8)
    return torch.where(values == 2, -1, values).reshape(shape)


def validate_expert_tensors(tensors, shape, group):
    # 2026-11-12: 로더가 dtype을 변환하기 전에 원본 저장 형식과 크기를 확인한다.
    rows, cols = shape
    if rows <= 0 or cols <= 0 or group <= 0 or cols % group:
        raise ValueError('invalid logical shape or group')
    expected = {'packed_codes': ('U8', ((rows * cols + 3) // 4,)),
                's0': ('F32', (rows, cols // group)),
                'log_mult': ('F32', (rows, cols // group)),
                'signs': ('I8', (cols,))}
    dtypes = {torch.uint8: 'U8', torch.int8: 'I8', torch.float32: 'F32'}
    for name, (dtype, tensor_shape) in expected.items():
        if name not in tensors:
            raise ValueError(f'missing expert tensor: {name}')
        value = tensors[name]
        if isinstance(value, torch.Tensor):
            actual_dtype, actual_shape = dtypes.get(value.dtype), tuple(value.shape)
        else:
            actual_dtype, actual_shape = value.get_dtype(), tuple(value.get_shape())
        if actual_dtype != dtype:
            raise ValueError(f'invalid dtype for {name}: expected {dtype}, got {actual_dtype}')
        if actual_shape != tensor_shape:
            raise ValueError(f'invalid shape for {name}: expected {tensor_shape}, got {actual_shape}')
    if isinstance(tensors['packed_codes'], torch.Tensor):
        unpack_codes(tensors['packed_codes'], shape)
