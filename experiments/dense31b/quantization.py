"""Bounded activation-aware ternary projections for Gemma 4 Dense."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.expert80_ternary.putare_ternary.packing import pack_codes, unpack_codes
from experiments.expert80_ternary.putare_ternary.quantization import rotate


def validate_projection(codes, scales, signs, group):
    if (group not in (64, 128) or codes.ndim != 2 or not codes.numel() or codes.dtype != torch.uint8
            or signs.ndim != 1 or not signs.numel() or signs.dtype != torch.int8 or signs.numel() % group
            or codes.shape[1] * 4 != signs.numel()
            or scales.dtype != torch.float32 or scales.shape != (codes.shape[0], signs.numel() // group)):
        raise ValueError('invalid ternary projection geometry or dtype')
    if not bool(torch.isfinite(scales).all()) or bool((scales < 0).any()):
        raise ValueError('scales must be finite and nonnegative')
    if not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError('invalid rotation signs')
    for chunk in codes.split(1024):
        if bool((chunk & (chunk >> 1) & 0x55).any()):
            raise ValueError('reserved ternary code')


@torch.no_grad()
def quantize_projection(weight, activation_factory, *, group=128, tile_width=512,
                        seed=0, row_chunk=256, device='cpu', damp=0.01):
    if (weight.ndim != 2 or not weight.is_floating_point() or not weight.numel()
            or group not in (64, 128) or weight.shape[1] % group
            or tile_width < group or tile_width > 512 or tile_width % group
            or row_chunk <= 0 or not math.isfinite(damp) or damp <= 0
            or not callable(activation_factory)):
        raise ValueError('invalid quantization geometry or settings')
    rows, width = weight.shape
    if not bool(torch.isfinite(weight).all()):
        raise ValueError('weight must be finite')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    signs = (torch.randint(0, 2, (width,), generator=generator, dtype=torch.int8) * 2 - 1)
    codes = torch.empty((rows, width // 4), dtype=torch.uint8)
    scales = torch.empty((rows, width // group), dtype=torch.float32)
    for start in range(0, width, tile_width):
        end = min(start + tile_width, width)
        tile_signs = signs[start:end].to(device)
        gram = torch.zeros((end - start, end - start), dtype=torch.float32, device=device)
        count = 0
        for batch in activation_factory():
            if not isinstance(batch, torch.Tensor) or batch.shape[-1] != width:
                raise ValueError('invalid calibration activation shape')
            x = batch.reshape(-1, width)[:, start:end].to(device=device, dtype=torch.float32)
            if not bool(torch.isfinite(x).all()):
                raise ValueError('calibration activations must be finite')
            rotated = rotate(x, tile_signs, 64)
            gram.add_(rotated.T @ rotated)
            count += x.shape[0]
        if count == 0:
            raise ValueError('calibration activations are empty')
        gram.div_(count)
        dead = gram.diag() == 0
        gram[dead, dead] = 1
        gram += damp * gram.diag().mean() * torch.eye(end - start, device=device)
        inverse = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(gram)), upper=True)
        for row in range(0, rows, row_chunk):
            stop = min(rows, row + row_chunk)
            w = rotate(weight[row:stop, start:end].to(device=device, dtype=torch.float32), tile_signs, 64)
            w[:, dead] = 0
            tile_codes = torch.zeros_like(w, dtype=torch.int8)
            tile_scales = torch.zeros((stop - row, (end - start) // group), device=device)
            for pos in range(0, end - start, group):
                part = w[:, pos:pos + group].clone()
                ordered = part.abs().sort(dim=1, descending=True).values
                sums = ordered.cumsum(dim=1)
                counts = torch.arange(1, group + 1, device=device, dtype=part.dtype)
                best = (sums.square() / counts).argmax(dim=1, keepdim=True)
                alpha = sums.gather(1, best) / (best + 1)
                errors = torch.empty_like(part)
                local = inverse[pos:pos + group, pos:pos + group]
                for column in range(group):
                    value = part[:, column]
                    code = value.sign() * ((value.abs() > alpha[:, 0] / 2) & (alpha[:, 0] > 0))
                    tile_codes[:, pos + column] = code.to(torch.int8)
                    error = (value - code * alpha[:, 0]) / local[column, column]
                    part[:, column:] -= error[:, None] * local[column, column:]
                    errors[:, column] = error
                tile_scales[:, pos // group] = alpha[:, 0]
                w[:, pos + group:] -= errors @ inverse[pos:pos + group, pos + group:]
            codes[row:stop, start // 4:end // 4] = pack_codes(tile_codes).reshape(stop - row, -1).cpu()
            scales[row:stop, start // group:end // group] = tile_scales.cpu()
    validate_projection(codes, scales, signs, group)
    return codes, scales, signs


class TernaryLinear(nn.Module):
    def __init__(self, codes, scales, signs, *, group=128, row_chunk=256):
        super().__init__()
        validate_projection(codes, scales, signs, group)
        if row_chunk <= 0:
            raise ValueError('row_chunk must be positive')
        self.register_buffer('codes', codes.contiguous())
        self.register_buffer('scales', scales.contiguous())
        self.register_buffer('signs', signs.contiguous())
        self.group, self.row_chunk = group, row_chunk

    def _rotated_weight(self, start, end):
        width = self.signs.numel()
        packed = self.codes[start:end].reshape(-1)
        decoded = unpack_codes(packed, (end - start, width)).to(self.scales.dtype)
        return decoded * self.scales[start:end].repeat_interleave(self.group, dim=1)

    def decoded_weight(self):
        rotated_weight = self._rotated_weight(0, self.codes.shape[0])
        return rotate(rotated_weight, torch.ones_like(self.signs), 64) * self.signs

    def forward(self, x):
        if x.shape[-1] != self.signs.numel():
            raise ValueError('input width differs from ternary projection')
        rotated = rotate(x.float(), self.signs, 64)
        values = [F.linear(rotated, self._rotated_weight(start, min(start + self.row_chunk, self.codes.shape[0])))
                  for start in range(0, self.codes.shape[0], self.row_chunk)]
        return torch.cat(values, dim=-1).to(x.dtype)
