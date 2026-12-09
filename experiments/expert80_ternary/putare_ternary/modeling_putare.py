"""Loading helpers for the compact Gemma text teacher."""
import torch
from torch import nn
from transformers import AutoModelForCausalLM, Gemma4ForCausalLM, Gemma4TextConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.activations import ACT2FN
from .configuration_putare import PutareConfig
from .quantization import TernaryLinear
from .packing import validate_expert_tensors


def _validate_checkpoint_headers(source, kwargs):
    # 2026-11-12: HF가 원본 정수를 변환해 잘못된 checkpoint를 정상 코드로 바꾸지 못하게 한다.
    from safetensors import safe_open
    from transformers.utils.hub import cached_file, get_checkpoint_shard_files
    config = kwargs.get('config')
    options = {name: kwargs[name] for name in ('cache_dir', 'revision', 'subfolder') if name in kwargs}
    options.update({'local_files_only': True, 'token': False})
    if not isinstance(config, PutareConfig):
        config = PutareConfig.from_pretrained(source, **options)
    if config.code_encoding != 'openbonsai_2bit_v1' or config.code_encoding_version != 1:
        raise ValueError('unsupported or legacy INT8 checkpoint; use its original bundle')
    filename = cached_file(source, 'model.safetensors', _raise_exceptions_for_missing_entries=False, **options)
    if filename is not None:
        files = [filename]
    else:
        index = cached_file(source, 'model.safetensors.index.json', _raise_exceptions_for_missing_entries=False, **options)
        if index is None:
            raise ValueError('local or cached safetensors checkpoint required for dtype validation')
        files, _ = get_checkpoint_shard_files(source, index, **options)
    expected = {}
    text = config.text_config
    for layer in range(text.num_hidden_layers):
        for expert in range(text.num_experts):
            for part, shape in config.code_logical_shape.items():
                prefix = f'base.model.layers.{layer}.experts.experts.{expert}.{part}.'
                expected[prefix] = (tuple(shape), {})
    for filename in files:
        with safe_open(filename, framework='pt', device='cpu') as shard:
            for key in shard.keys():
                prefix, _, suffix = key.rpartition('.')
                prefix += '.'
                if prefix in expected and suffix in ('packed_codes', 's0', 'log_mult', 'signs'):
                    if suffix in expected[prefix][1]:
                        raise ValueError(f'duplicate expert tensor: {key}')
                    expected[prefix][1][suffix] = shard.get_slice(key)
            # get_slice metadata must be consumed while its shard is open.
            for prefix, (shape, parts) in expected.items():
                for name, value in list(parts.items()):
                    if not isinstance(value, tuple):
                        parts[name] = (value.get_dtype(), tuple(value.get_shape()))
    for prefix, (shape, parts) in expected.items():
        class Header:
            def __init__(self, item): self.item = item
            def get_dtype(self): return self.item[0]
            def get_shape(self): return self.item[1]
        validate_expert_tensors({name: Header(value) for name, value in parts.items()}, shape, config.group_size)


class TernaryExpert(nn.Module):
    # 2026-11-12: gate와 up의 padding 위치를 분리해 원래 비선형 연산 순서를 보존한다.
    def __init__(self, gate_up, down, logical_intermediate, activation):
        super().__init__()
        self.gate_up = gate_up
        self.down = down
        self.logical_intermediate = logical_intermediate
        self.act_fn = ACT2FN[activation]

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.act_fn(gate) * up)


class TernaryExperts(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = nn.ModuleList(experts)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        # 2026-11-12: Gemma의 토큰별 전문가 dispatch와 router 가중치를 유지한다.
        output = torch.zeros_like(hidden_states)
        for expert_id, expert in enumerate(self.experts):
            token, position = torch.where(top_k_index == expert_id)
            if token.numel():
                # 2026-11-13: Dust hook이 routed 행을 원래 토큰에 정확히 대응시킨다.
                expert._dust_token_ids = token
                try:
                    contribution = expert(hidden_states[token]) * top_k_weights[token, position, None]
                finally:
                    del expert._dust_token_ids
                output.index_add_(0, token, contribution.to(output.dtype))
        return output


def empty_experts(config, block, group):
    width = config.hidden_size
    intermediate = config.moe_intermediate_size
    padded = ((intermediate + block - 1) // block) * block
    def linear(rows, cols):
        return TernaryLinear(torch.zeros(rows, cols, dtype=torch.int8),
                             torch.zeros(rows, cols // group), torch.ones(cols, dtype=torch.int8), block)
    return TernaryExperts([TernaryExpert(linear(2 * padded, width), linear(width, padded), intermediate,
                                         config.hidden_activation) for _ in range(config.num_experts)])


class PutareForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = PutareConfig
    supports_gradient_checkpointing = True
    _tied_weights_keys = {'base.lm_head.weight': 'base.model.embed_tokens.weight'}

    def __init__(self, config, base_model=None):
        super().__init__(config)
        if config.code_encoding != 'openbonsai_2bit_v1' or config.code_encoding_version != 1:
            raise ValueError('unsupported or legacy INT8 checkpoint; use its original bundle')
        text_config = config.text_config
        self.base = base_model if base_model is not None else Gemma4ForCausalLM(text_config)
        if base_model is None:
            for layer in self.base.model.layers:
                layer.experts = empty_experts(text_config, config.block_size, config.group_size)
        self.post_init()
        if base_model is not None and getattr(base_model, 'generation_config', None) is not None:
            # 2026-11-13: text config로 합성한 기본값 대신 교사의 전체 EOS 및 생성 정책을 보존한다.
            import copy
            self.generation_config = copy.deepcopy(base_model.generation_config)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for module in self.modules():
            if isinstance(module, TernaryLinear):
                module.log_mult.requires_grad_(True)

    def get_input_embeddings(self):
        return self.base.get_input_embeddings()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # 2026-11-12: HF 로더가 parameter 객체를 교체하므로 로딩 뒤 학습 범위를 재설정한다.
        # 2026-11-12: HF 기본 로더의 누락 가중치 초기화가 손상 체크포인트를 숨기지 않게 한다.
        _validate_checkpoint_headers(args[0] if args else kwargs.get('pretrained_model_name_or_path'), kwargs)
        requested_info = kwargs.pop('output_loading_info', False)
        model, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('unexpected_keys'):
            raise ValueError(f"invalid checkpoint: missing, mismatched or unexpected keys: {info}")
        for module in model.modules():
            if isinstance(module, TernaryLinear):
                if module.packed_codes.device.type == 'meta':
                    raise ValueError('packed codes remain on meta device')
                _ = module.codes
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for module in model.modules():
            if isinstance(module, TernaryLinear):
                module.log_mult.requires_grad_(True)
        return (model, info) if requested_info else model

    def get_output_embeddings(self):
        return self.base.get_output_embeddings()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        return self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        return self.base.gradient_checkpointing_disable()

    def forward(self, *args, **kwargs):
        return self.base(*args, **kwargs)


PutareForCausalLM.register_for_auto_class('AutoModelForCausalLM')


def load_bf16(model_dir, device='cpu'):
    # 2026-11-12: 기준 교사 정밀도와 tied embedding을 HF의 기본 로더로 유지한다.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, local_files_only=True)
    if torch.device(device).type == 'cpu':
        # 2026-11-12: 작은 전문가 폭은 CPU grouped_mm 정렬 제약을 만족하지 않을 수 있다.
        model.config._experts_implementation = 'eager'
    return model.to(device).eval()
