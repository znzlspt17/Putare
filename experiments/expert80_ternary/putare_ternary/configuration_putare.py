"""Serializable configuration for the experimental ternary Gemma wrapper."""
from transformers import Gemma4TextConfig, PreTrainedConfig


class PutareConfig(PreTrainedConfig):
    model_type = 'putare_ternary'

    def __init__(self, text_config=None, block_size=256, group_size=128, code_encoding=None, code_encoding_version=None, code_logical_shape=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = Gemma4TextConfig.from_dict(text_config) if isinstance(text_config, dict) else text_config
        self.block_size = block_size
        self.group_size = group_size
        self.code_encoding = code_encoding
        self.code_encoding_version = code_encoding_version if code_encoding_version is not None else (1 if code_encoding == 'openbonsai_2bit_v1' else None)
        if self.text_config is not None:
            width = self.text_config.hidden_size
            padded = ((self.text_config.moe_intermediate_size + block_size - 1) // block_size) * block_size
            expected_shapes = {'gate_up': [2 * padded, width], 'down': [width, padded]}
            if code_logical_shape is not None and code_logical_shape != expected_shapes:
                raise ValueError('checkpoint logical shapes do not match text configuration')
            self.code_logical_shape = expected_shapes
        else:
            self.code_logical_shape = code_logical_shape


PutareConfig.register_for_auto_class()
