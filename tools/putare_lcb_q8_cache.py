"""Gemma 4 단일 시퀀스 추론을 위한 GGML Q8_0 KV 캐시.

각 head의 마지막 차원 32개마다 int8 값과 FP16 스케일 하나를 저장한다.
attention 입력을 만들 때 캐시를 일시적으로 복원하므로 긴 컨텍스트에서는 느리다.
"""
import torch
from transformers.cache_utils import Cache, CacheLayerMixin


GROUP_SIZE = 32


def q8_quantize(values):
    if values.ndim == 0 or values.shape[-1] % GROUP_SIZE:
        raise ValueError("Q8_0 requires a head dimension divisible by 32")
    if not values.is_floating_point() or not torch.isfinite(values).all():
        raise ValueError("Q8_0 requires finite floating point values")
    grouped = values.float().reshape(*values.shape[:-1], -1, GROUP_SIZE)
    scale = grouped.abs().amax(dim=-1) / 127.0
    stored_scale = scale.to(torch.float16)
    if not torch.isfinite(stored_scale).all():
        raise ValueError("Q8_0 scale exceeds FP16 range")
    inverse = torch.where(scale != 0, scale.reciprocal(), 0.0)
    scaled = grouped * inverse.unsqueeze(-1)
    # ggml의 roundf는 중간값을 0에서 멀어지는 쪽으로 반올림한다.
    magnitude = scaled.abs()
    whole = magnitude.floor()
    codes = torch.copysign(whole + ((magnitude - whole) >= 0.5), scaled)
    return codes.clamp(-127, 127).to(torch.int8).reshape(values.shape), stored_scale


def q8_dequantize(codes, scales, dtype):
    if codes.dtype != torch.int8 or scales.dtype != torch.float16:
        raise ValueError("invalid Q8_0 storage dtype")
    if codes.shape[-1] % GROUP_SIZE or scales.shape != (*codes.shape[:-1], codes.shape[-1] // GROUP_SIZE):
        raise ValueError("invalid Q8_0 storage shape")
    grouped = codes.reshape(*codes.shape[:-1], -1, GROUP_SIZE)
    return (grouped.float() * scales.float().unsqueeze(-1)).reshape(codes.shape).to(dtype)


class Q8Layer(CacheLayerMixin):
    is_croppable = False
    supports_early_init = False

    def __init__(self, sliding_window=None):
        super().__init__()
        self.sliding_window = sliding_window
        self.is_sliding = sliding_window is not None
        self.cumulative_length = 0
        self.key_scales = None
        self.value_scales = None

    def lazy_initialization(self, key_states, value_states):
        if key_states.ndim != 4 or value_states.shape != key_states.shape:
            raise ValueError("KV states require equal batch/head/token/head_dim shapes")
        if key_states.shape[0] != 1 or key_states.shape[-1] % GROUP_SIZE:
            raise ValueError("Q8_0 cache supports batch size 1 and head dimensions divisible by 32")
        if key_states.device != value_states.device or key_states.dtype != value_states.dtype:
            raise ValueError("K and V device and dtype must match")
        self.device, self.dtype = key_states.device, key_states.dtype
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if args or kwargs:
            raise ValueError("cache position overrides are unsupported")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if (key_states.ndim != 4 or key_states.shape != value_states.shape
                or key_states.shape[0] != 1 or key_states.device != self.device
                or value_states.device != self.device or key_states.dtype != self.dtype
                or value_states.dtype != self.dtype):
            raise ValueError("inconsistent KV states")
        new_keys, new_key_scales = q8_quantize(key_states)
        new_values, new_value_scales = q8_quantize(value_states)
        if self.keys is None:
            keys, values = new_keys, new_values
            key_scales, value_scales = new_key_scales, new_value_scales
        else:
            if key_states.shape[:2] != self.keys.shape[:2] or key_states.shape[-1] != self.keys.shape[-1]:
                raise ValueError("KV head layout changed")
            keys = torch.cat((self.keys, new_keys), dim=-2)
            values = torch.cat((self.values, new_values), dim=-2)
            key_scales = torch.cat((self.key_scales, new_key_scales), dim=-2)
            value_scales = torch.cat((self.value_scales, new_value_scales), dim=-2)
        self.cumulative_length += key_states.shape[-2]
        result_keys = q8_dequantize(keys, key_scales, self.dtype)
        result_values = q8_dequantize(values, value_scales, self.dtype)
        if self.is_sliding:
            keep = self.sliding_window - 1
            # clone으로 슬라이싱 뷰가 이전 대형 저장소를 붙잡지 않게 한다.
            self.keys, self.values = keys[..., -keep:, :].clone(), values[..., -keep:, :].clone()
            self.key_scales = key_scales[..., -keep:, :].clone()
            self.value_scales = value_scales[..., -keep:, :].clone()
        else:
            self.keys, self.values = keys, values
            self.key_scales, self.value_scales = key_scales, value_scales
        return result_keys, result_values

    def get_seq_length(self):
        return self.cumulative_length

    def get_mask_sizes(self, query_length):
        if not self.is_sliding:
            return self.cumulative_length + query_length, 0
        offset = max(self.cumulative_length - self.sliding_window + 1, 0)
        length = min(self.cumulative_length, self.sliding_window - 1) + query_length
        return length, offset

    def get_max_length(self):
        return self.sliding_window if self.is_sliding else -1

    def reset(self):
        self.keys = self.values = self.key_scales = self.value_scales = None
        self.is_initialized = False
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx):
        raise ValueError("beam search is not supported by this cache")

    def offload(self):
        raise ValueError("cache offloading is not supported")

    def prefetch(self):
        raise ValueError("cache offloading is not supported")


def make_q8_cache(config):
    text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    types = getattr(text, "layer_types", None)
    if not types or len(types) != text.num_hidden_layers:
        raise ValueError("model must specify every attention layer type")
    if getattr(text, "num_kv_shared_layers", 0):
        raise ValueError("shared KV layers are not supported")
    sliding_window = getattr(text, "sliding_window", None)
    layers = []
    for layer_type in types:
        if layer_type == "full_attention":
            layers.append(Q8Layer())
        elif layer_type == "sliding_attention" and isinstance(sliding_window, int) and sliding_window >= 2:
            layers.append(Q8Layer(sliding_window))
        else:
            raise ValueError(f"unsupported attention type or sliding window: {layer_type}")
    return Cache(layers=layers)


def cache_storage_bytes(cache):
    return sum(t.numel() * t.element_size()
               for layer in cache.layers
               for t in (layer.keys, layer.values, layer.key_scales, layer.value_scales)
               if t is not None)


def capacity_probe(config, device, max_context=262144, dtype=torch.bfloat16):
    """모델 적재 후 호출해 실제 캐시와 한 토큰 업데이트 임시 메모리를 할당한다."""
    if type(max_context) is not int or max_context < 2:
        raise ValueError("max_context must be at least 2")
    device = torch.device(device)
    text = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
    per_layer = getattr(text, "per_layer_config", None)
    if per_layer is None or len(per_layer) != text.num_hidden_layers:
        raise ValueError("per-layer head geometry is required")
    cache = make_q8_cache(config)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        before = None
    for layer, geometry in zip(cache.layers, per_layer, strict=True):
        length = min(max_context - 1, layer.sliding_window - 1) if layer.is_sliding else max_context - 1
        shape = (1, geometry.num_key_value_heads, length, geometry.head_dim)
        if geometry.head_dim % GROUP_SIZE:
            raise ValueError("head dimension must be divisible by 32")
        layer.keys = torch.zeros(shape, dtype=torch.int8, device=device)
        layer.values = torch.zeros(shape, dtype=torch.int8, device=device)
        scale_shape = (*shape[:-1], shape[-1] // GROUP_SIZE)
        layer.key_scales = torch.zeros(scale_shape, dtype=torch.float16, device=device)
        layer.value_scales = torch.zeros(scale_shape, dtype=torch.float16, device=device)
        layer.dtype, layer.device, layer.is_initialized = dtype, device, True
        layer.cumulative_length = max_context - 1
    for layer, geometry in zip(cache.layers, per_layer, strict=True):
        shape = (1, geometry.num_key_value_heads, 1, geometry.head_dim)
        current = torch.zeros(shape, dtype=dtype, device=device)
        keys, values = layer.update(current, current)
        del keys, values, current
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    else:
        peak = None
    return {
        "context": max_context, "layers": len(cache.layers),
        "q8_storage_bytes": cache_storage_bytes(cache),
        "allocated_before_bytes": before, "peak_allocated_bytes": peak,
        "update_completed": True,
    }
