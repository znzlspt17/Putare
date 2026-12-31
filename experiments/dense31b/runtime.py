"""Gemma 4 dense 텍스트 모델의 계층 단위 오프로딩 실행기."""
import gc
import hashlib
import json
import mmap
from pathlib import Path
import sys
import tempfile
import time
import weakref

import torch
from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig, GenerationConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

from .gguf import ASSETS, PREFIX, _source_tensors, inspect, sha256

DTYPES = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32,
          'I8': torch.int8, 'U8': torch.uint8}


class _CaptureComplete(Exception):
    pass


def _stage_layer(module, args):
    previous = []
    try:
        for child in module.modules():
            for name, tensor in list(child._parameters.items()):
                if tensor is not None and tensor.device.type != 'cuda':
                    previous.append((child, '_parameters', name, tensor))
                    child._parameters[name] = torch.nn.Parameter(tensor.detach().to('cuda'), requires_grad=False)
            for name, tensor in list(child._buffers.items()):
                if tensor is not None and tensor.device.type != 'cuda':
                    previous.append((child, '_buffers', name, tensor))
                    child._buffers[name] = tensor.to('cuda')
        module._dense_cpu_tensors = previous
    except BaseException:
        for child, registry, name, tensor in previous:
            getattr(child, registry)[name] = tensor
        raise


def _unstage_layer(module, args, output):
    for child, registry, name, tensor in getattr(module, '_dense_cpu_tensors', []):
        getattr(child, registry)[name] = tensor
    module._dense_cpu_tensors = []


def _stage_calibration_layer(module, index, tensors):
    previous = []
    prefix = f'{PREFIX}layers.{index}.'
    try:
        for child_name, child in module.named_modules():
            for registry in ('_parameters', '_buffers'):
                for name, value in list(getattr(child, registry).items()):
                    if value is None or value.device.type == 'cuda':
                        continue
                    key = prefix + (child_name + '.' if child_name else '') + name
                    info = tensors.get(key)
                    if info is None:
                        device_value = value.to('cuda')
                    else:
                        raw = bytearray(info['size'])
                        with Path(info['path']).open('rb') as stream:
                            stream.seek(info['start'])
                            if stream.readinto(raw) != len(raw):
                                raise ValueError('truncated streamed tensor')
                        device_value = torch.frombuffer(raw, dtype=DTYPES[info['dtype']]).reshape(info['shape']).to('cuda')
                    previous.append((child, registry, name, value))
                    if registry == '_parameters':
                        device_value = torch.nn.Parameter(device_value, requires_grad=False)
                    getattr(child, registry)[name] = device_value
        module._dense_cpu_tensors = previous
    except BaseException:
        for child, registry, name, value in previous:
            getattr(child, registry)[name] = value
        raise


def _enable_cpu_stream(model, tensors, device='cpu'):
    hooks = []
    for index, layer in enumerate(model.model.layers):
        entries = []
        prefix = f'{PREFIX}layers.{index}.'
        for child_name, child in layer.named_modules():
            for registry in ('_parameters', '_buffers'):
                for name, value in list(getattr(child, registry).items()):
                    if value is None:
                        continue
                    key = prefix + (child_name + '.' if child_name else '') + name
                    info = tensors[key]
                    placeholder = torch.empty(value.shape, dtype=value.dtype, device='meta')
                    if registry == '_parameters':
                        placeholder = torch.nn.Parameter(placeholder, requires_grad=False)
                    getattr(child, registry)[name] = placeholder
                    entries.append((child, registry, name, placeholder, info))

        def load(module, args, records=entries):
            try:
                for child, registry, name, placeholder, info in records:
                    raw = bytearray(info['size'])
                    with Path(info['path']).open('rb') as stream:
                        stream.seek(info['start'])
                        if stream.readinto(raw) != len(raw):
                            raise ValueError('truncated streamed tensor')
                    value = torch.frombuffer(raw, dtype=DTYPES[info['dtype']]).reshape(info['shape'])
                    if device != 'cpu':
                        value = value.to(device)
                    if registry == '_parameters':
                        value = torch.nn.Parameter(value, requires_grad=False)
                    getattr(child, registry)[name] = value
            except BaseException:
                for child, registry, name, placeholder, info in records:
                    getattr(child, registry)[name] = placeholder
                raise

        def release(module, args, output, records=entries):
            for child, registry, name, placeholder, info in records:
                getattr(child, registry)[name] = placeholder

        hooks.append(layer.register_forward_pre_hook(load))
        hooks.append(layer.register_forward_hook(release, always_call=True))
    return hooks


class DenseModel:
    def __init__(self, path, *, delta=None, device='cuda', resident_layers=0, load_tokenizer=True, verify=True, stream_cpu=False):
        self.path = Path(path).resolve()
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda') or self.device.index not in (None, 0):
            raise ValueError('device must be cpu or cuda:0')
        if type(resident_layers) is not int or resident_layers < 0 or (self.device.type == 'cpu' and resident_layers):
            raise ValueError('invalid resident layer count')
        if self.device.type == 'cuda' and (not torch.cuda.is_available() or not torch.version.hip):
            raise ValueError('a ROCm GPU is required')
        self.details = inspect(self.path, verify=verify)
        if stream_cpu and (resident_layers or delta is not None or self.details['quantized']):
            raise ValueError('host streaming requires an unmodified baseline and zero resident layers')
        self._file = self.path.open('rb')
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._assets_dir = None
        self.tokenizer = None
        if load_tokenizer:
            self._assets_dir = tempfile.TemporaryDirectory(prefix='putare-dense-tokenizer-')
            for name, value in self.details['assets'].items():
                if name not in ASSETS:
                    raise ValueError('unexpected asset name')
                (Path(self._assets_dir.name) / name).write_text(value, encoding='utf-8')
            self.tokenizer = AutoTokenizer.from_pretrained(self._assets_dir.name, local_files_only=True)
        config = json.loads(self.details['assets']['config.json'])['text_config']
        config = Gemma4TextConfig.from_dict(config)
        if resident_layers > config.num_hidden_layers:
            raise ValueError('resident layer count exceeds model layers')
        self.resident_layers = resident_layers
        with torch.device('meta'):
            self.model = Gemma4ForCausalLM(config)
        quantized_fields = set()
        if self.details['quantized']:
            from .quantization import TernaryLinear
            for name, spec in self.details['quantized'].items():
                parts = name.split('.')
                if (len(parts) != 7 or parts[:3] != ['model', 'language_model', 'layers']
                        or not parts[3].isdecimal() or parts[4] != 'mlp'
                        or parts[5] not in ('gate_proj', 'up_proj', 'down_proj') or parts[6] != 'weight'):
                    raise ValueError('invalid quantized projection name')
                layer = int(parts[3])
                if not 0 <= layer < len(self.model.model.layers):
                    raise ValueError('quantized layer outside model')
                keys = [name + '.' + field for field in ('codes', 'scales', 'signs')]
                quantized_fields.update(keys)
                values = [self._mapped_tensor(key) for key in keys]
                old = getattr(self.model.model.layers[layer].mlp, parts[5])
                if values[0].shape != (old.out_features, old.in_features // 4) or values[2].numel() != old.in_features:
                    raise ValueError('quantized projection dimensions differ')
                setattr(self.model.model.layers[layer].mlp, parts[5], TernaryLinear(*values, group=spec['group']))
        state = {}
        for name, info in self.details['tensors'].items():
            if name in quantized_fields:
                continue
            if not name.startswith(PREFIX):
                raise ValueError('unexpected tensor prefix')
            key = 'model.' + name[len(PREFIX):]
            state[key] = torch.frombuffer(self._map, dtype=DTYPES[info['dtype']],
                                          count=info['size'] // torch.empty((), dtype=DTYPES[info['dtype']]).element_size(),
                                          offset=info['start']).reshape(info['shape'])
        missing, unexpected = self.model.load_state_dict(state, strict=False, assign=True)
        for name in self.details['quantized']:
            prefix = 'model.' + name[len(PREFIX):].removesuffix('.weight')
            for suffix in ('codes', 'scales', 'signs'):
                missing.remove(prefix + '.' + suffix)
        if 'lm_head.weight' in missing and config.tie_word_embeddings:
            self.model.lm_head.weight = self.model.model.embed_tokens.weight
            missing.remove('lm_head.weight')
        if missing or unexpected:
            raise ValueError(f'text tensor inventory mismatch: missing={missing}, unexpected={unexpected}')
        self.model.model.rotary_emb = Gemma4TextRotaryEmbedding(config)
        embedding = self.model.model.embed_tokens
        embedding.embed_scale = torch.nn.Buffer(torch.tensor(embedding.scalar_embed_scale), persistent=False)
        if config.hidden_size_per_layer_input:
            embedding = self.model.model.embed_tokens_per_layer
            embedding.embed_scale = torch.nn.Buffer(torch.tensor(embedding.scalar_embed_scale), persistent=False)
        if 'generation_config.json' in self.details['assets']:
            self.model.generation_config = GenerationConfig.from_dict(json.loads(self.details['assets']['generation_config.json']))
        meta_buffers = [name for name, value in self.model.named_buffers() if value.device.type == 'meta']
        if meta_buffers:
            raise ValueError(f'uninitialized model buffers: {meta_buffers}')
        self.model.eval()
        self._hooks = []
        if self.device.type == 'cuda':
            # 최상위 입력·출력 텐서는 상주시키고 decoder 하나씩만 전송한다.
            for name, module in self.model.model.named_children():
                if name != 'layers':
                    module.to(self.device)
            self.model.lm_head.weight = self.model.model.embed_tokens.weight
            for index, layer in enumerate(self.model.model.layers if not stream_cpu else []):
                if index < resident_layers:
                    _stage_layer(layer, ())
                    continue
                self._hooks.append(layer.register_forward_pre_hook(_stage_layer))
                self._hooks.append(layer.register_forward_hook(_unstage_layer, always_call=True))
        if stream_cpu:
            self._hooks.extend(_enable_cpu_stream(self.model, self.details['tensors'], str(self.device)))
        if delta is not None:
            self.apply_delta(delta)

    def _mapped_tensor(self, name):
        info = self.details['tensors'][name]
        return torch.frombuffer(self._map, dtype=DTYPES[info['dtype']],
                                count=info['size'] // torch.empty((), dtype=DTYPES[info['dtype']]).element_size(),
                                offset=info['start']).reshape(info['shape'])

    def read_tensor(self, name):
        info = self.details['tensors'][name]
        raw = bytearray(info['size'])
        with Path(info['path']).open('rb') as stream:
            stream.seek(info['start'])
            if stream.readinto(raw) != len(raw):
                raise ValueError('truncated tensor')
        return torch.frombuffer(raw, dtype=DTYPES[info['dtype']]).reshape(info['shape'])

    def close(self):
        if self._map is None:
            return
        if self.model is not None:
            self._mapped_refs = [weakref.ref(value) for value in self.model.parameters()]
            self._mapped_refs.extend(weakref.ref(value) for value in self.model.buffers())
            self._mapped_refs.append(weakref.ref(self.model))
            for hook in self._hooks:
                hook.remove()
            self._hooks.clear()
            self.model = None
        gc.collect()
        if any(ref() is not None for ref in self._mapped_refs) or sys.getrefcount(self._map) > 2:
            raise RuntimeError('model or tensors are still externally referenced')
        self._map.close()
        self._map = None
        self._file.close()
        if self._assets_dir is not None:
            self._assets_dir.cleanup()
            self._assets_dir = None

    def replace_projection(self, layer_index, projection, codes, scales, signs, *, group=128):
        from .quantization import TernaryLinear

        if not 0 <= layer_index < len(self.model.model.layers) or projection not in ('gate_proj', 'up_proj', 'down_proj'):
            raise ValueError('invalid layer projection')
        name = f'{PREFIX}layers.{layer_index}.mlp.{projection}.weight'
        shape = self.details['tensors'][name]['shape']
        if list(codes.shape) != [shape[0], shape[1] // 4] or signs.numel() != shape[1]:
            raise ValueError('projection dimensions differ from base')
        module = TernaryLinear(codes, scales, signs, group=group)
        if self.device.type == 'cuda' and layer_index < self.resident_layers:
            module.to(self.device)
        setattr(self.model.model.layers[layer_index].mlp, projection, module)

    def capture_inputs(self, layer_index, projections, input_batches):
        if not 0 <= layer_index < len(self.model.model.layers):
            raise ValueError('invalid layer index')
        if not projections or not set(projections) <= {'gate_proj', 'up_proj', 'down_proj'}:
            raise ValueError('invalid projection inventory')
        layer = self.model.model.layers[layer_index]
        captured = {name: [] for name in projections}
        hooks = []
        active_mask = None
        for name in projections:
            def capture(module, args, target=name):
                value = args[0].detach()
                if active_mask is not None:
                    if tuple(value.shape[:-1]) != tuple(active_mask.shape):
                        raise ValueError('attention mask does not match projection inputs')
                    value = value[active_mask]
                else:
                    value = value.reshape(-1, value.shape[-1])
                value = value.cpu().clone()
                captured[target].append(value)
            hooks.append(getattr(layer.mlp, name).register_forward_pre_hook(capture))
        def stop(module, args, output):
            raise _CaptureComplete()
        hooks.append(layer.register_forward_hook(stop))
        try:
            with torch.inference_mode():
                for batch in input_batches:
                    inputs = {'input_ids': batch} if isinstance(batch, torch.Tensor) else batch
                    inputs = {key: value.to(self.device) for key, value in inputs.items()}
                    active_mask = inputs.get('attention_mask')
                    if active_mask is not None:
                        active_mask = active_mask.bool()
                    try:
                        self.model.model(**inputs, use_cache=False)
                    except _CaptureComplete:
                        pass
        finally:
            for hook in hooks:
                hook.remove()
        if any(not values for values in captured.values()):
            raise ValueError('projection received no calibration inputs')
        return captured

    def prepare_layerwise(self, batches, spool_dir=None):
        config = self.model.config
        if config.hidden_size_per_layer_input or config.num_kv_shared_layers:
            raise ValueError('layerwise calibration requires no PLE or cross-layer shared KV')
        rows = []
        with torch.inference_mode():
            for batch in batches:
                ids = batch['input_ids'].to(self.device)
                mask = batch['attention_mask'].to(self.device)
                if ids.shape != mask.shape or not bool(mask.all()):
                    raise ValueError('layerwise calibration requires unpadded batches')
                hidden = self.model.model.embed_tokens(ids).cpu()
                rows.append({'hidden': hidden, 'mask': mask.cpu()})
        return {'layer': 0, 'rows': rows}

    def _layerwise(self, state, layer_index, projections, advance):
        from transformers.models.gemma4.modeling_gemma4 import create_causal_mask, create_sliding_window_causal_mask
        if state['layer'] != layer_index:
            raise ValueError('layerwise state position differs')
        if not set(projections) <= {'gate_proj', 'up_proj', 'down_proj'}:
            raise ValueError('invalid projection')
        layer = self.model.model.layers[layer_index]
        captured = {name: [] for name in projections}
        hooks = []
        for name in projections:
            def capture(module, args, target=name):
                captured[target].append(args[0].detach().reshape(-1, args[0].shape[-1]).cpu().clone())
            hooks.append(getattr(layer.mlp, name).register_forward_pre_hook(capture))
        staged = self.device.type == 'cuda' and layer_index >= self.resident_layers
        outputs = []
        try:
            if staged:
                _stage_calibration_layer(layer, layer_index, self.details['tensors'])
            with torch.inference_mode():
                for row in state['rows']:
                    hidden, mask = row['hidden'].to(self.device), row['mask'].to(self.device)
                    positions = torch.arange(hidden.shape[1], device=self.device).unsqueeze(0)
                    args = dict(config=self.model.config, inputs_embeds=hidden, attention_mask=mask,
                                past_key_values=None, position_ids=positions)
                    kind = self.model.config.layer_types[layer_index]
                    causal = (create_causal_mask if kind == 'full_attention' else create_sliding_window_causal_mask)(**args)
                    positional = self.model.model.rotary_emb(hidden, positions, kind)
                    output = layer.forward(hidden, None, shared_kv_states={}, position_embeddings=positional,
                                           attention_mask=causal, position_ids=positions, past_key_values=None)
                    if advance:
                        outputs.append(output.cpu())
            if advance:
                for row, output in zip(state['rows'], outputs, strict=True):
                    row['hidden'] = output
                state['layer'] += 1
        finally:
            if staged:
                _unstage_layer(layer, (), None)
            for hook in hooks:
                hook.remove()
        return captured

    def capture_layerwise(self, state, layer, projections):
        return self._layerwise(state, layer, projections, False)

    def advance_layerwise(self, state, layer):
        self._layerwise(state, layer, (), True)
        return state

    def generate(self, input_ids, attention_mask=None, *, max_new_tokens, temperature=1.0, top_p=0.95,
                 top_k=64, seed=42):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or max_new_tokens <= 0:
            raise ValueError('one nonempty prompt and positive max_new_tokens required')
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        devices = [0] if self.device.type == 'cuda' else []
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            options = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                           return_dict_in_generate=True)
            if temperature > 0:
                options.update(temperature=temperature, top_p=top_p, top_k=top_k)
            result = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **options)
        tokens = result.sequences[0, input_ids.shape[-1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        return {'token_ids': tokens, 'prompt_tokens': input_ids.shape[-1], 'completion_tokens': len(tokens),
                'stop_reason': 'eog' if tokens and tokens[-1] in eos else 'length'}

    def apply_delta(self, manifest_path):
        from .delta import DeltaStore

        path = Path(manifest_path)
        directory = path if path.is_dir() else path.parent
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        store = DeltaStore.open(directory, self.path, manifest['calibration_sha256'], manifest['settings'])
        for layer in store.completed_layers:
            tensors = store.load_layer(layer)
            expected = {f'{PREFIX}layers.{layer}.mlp.{name}.weight' for name in ('gate_proj', 'up_proj', 'down_proj')}
            if set(tensors) != expected:
                raise ValueError('delta projection inventory differs')
            for name, (codes, scales, signs, group) in tensors.items():
                self.replace_projection(layer, name.split('.')[-2], codes, scales, signs, group=group)


def _source_model(source, device, resident_layers, stream_cpu=False):
    from safetensors import safe_open

    source = Path(source)
    config = Gemma4TextConfig.from_dict(json.loads((source / 'config.json').read_text(encoding='utf-8'))['text_config'])
    with torch.device('meta'):
        model = Gemma4ForCausalLM(config)
    state = {}
    for shard in sorted(source.glob('*.safetensors')):
        with safe_open(str(shard), framework='pt', device='cpu') as reader:
            for name in reader.keys():
                if name.startswith(PREFIX):
                    key = 'model.' + name[len(PREFIX):]
                    if key in state:
                        raise ValueError('duplicate source text tensor')
                    state[key] = reader.get_tensor(name)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if 'lm_head.weight' in missing and config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
        missing.remove('lm_head.weight')
    if missing or unexpected:
        raise ValueError(f'source text inventory mismatch: missing={missing}, unexpected={unexpected}')
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(config)
    embedding = model.model.embed_tokens
    embedding.embed_scale = torch.nn.Buffer(torch.tensor(embedding.scalar_embed_scale), persistent=False)
    if config.hidden_size_per_layer_input:
        embedding = model.model.embed_tokens_per_layer
        embedding.embed_scale = torch.nn.Buffer(torch.tensor(embedding.scalar_embed_scale), persistent=False)
    if device.type == 'cuda':
        for name, module in model.model.named_children():
            if name != 'layers':
                module.to(device)
        model.lm_head.weight = model.model.embed_tokens.weight
        for index, layer in enumerate(model.model.layers if not stream_cpu else []):
            if index < resident_layers:
                _stage_layer(layer, ())
                continue
            layer.register_forward_pre_hook(_stage_layer)
            layer.register_forward_hook(_unstage_layer, always_call=True)
    if stream_cpu:
        tensors = {item['name']: item for shard in sorted(source.glob('*.safetensors')) for item in _source_tensors(shard)}
        _enable_cpu_stream(model, tensors, str(device))
    return model.eval()


def _smoke_trace(model, input_ids, device, decode_steps):
    import psutil

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    sync()
    started = time.perf_counter()
    output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    sync()
    hashes, tokens = [], []
    decode_start = None
    for step in range(decode_steps + 1):
        logits = output.logits[0, -1].float().contiguous().cpu()
        hashes.append(hashlib.sha256(logits.numpy().tobytes()).hexdigest())
        if step == decode_steps:
            break
        token = int(logits.argmax())
        tokens.append(token)
        if decode_start is None:
            ttft = time.perf_counter() - started
            decode_start = time.perf_counter()
        output = model(input_ids=torch.tensor([[token]], device=device),
                       past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
        sync()
    elapsed = time.perf_counter() - decode_start
    memory = psutil.Process().memory_info()
    return {'logits_sha256': hashes, 'generated_tokens': tokens, 'ttft_seconds': ttft,
            'decode_tps': decode_steps / elapsed, 'process_rss_bytes': memory.rss,
            'process_peak_working_set_bytes': getattr(memory, 'peak_wset', None),
            'torch_peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'torch_peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None}


def smoke(source, base, token_ids, *, device='cuda', decode_steps=8, resident_layers=0, stream_cpu=False):
    device = torch.device(device)
    if stream_cpu and resident_layers:
        raise ValueError('host streaming requires zero resident layers')
    if not token_ids or any(type(token) is not int or token < 0 for token in token_ids) or decode_steps < 1:
        raise ValueError('invalid smoke tokens or decode count')
    if device.type == 'cuda' and (not torch.cuda.is_available() or not torch.version.hip):
        raise ValueError('a ROCm GPU is required')
    if type(resident_layers) is not int or resident_layers < 0 or (device.type == 'cpu' and resident_layers):
        raise ValueError('invalid resident layer count')
    config = json.loads((Path(source) / 'config.json').read_text(encoding='utf-8'))['text_config']
    if resident_layers > config['num_hidden_layers']:
        raise ValueError('resident layer count exceeds model layers')
    details = inspect(base, verify=True)
    source_path = Path(source)
    source_hashes = {name: sha256(source_path / name) for name in details['sources']}
    if source_hashes != details['sources']:
        raise ValueError('source files differ from baseline GGUF provenance')
    inputs = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        source_model = _source_model(source, device, resident_layers, stream_cpu)
        try:
            reference = _smoke_trace(source_model, inputs, device, decode_steps)
        finally:
            del source_model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        runtime = DenseModel(base, device=str(device), resident_layers=resident_layers, load_tokenizer=False, stream_cpu=stream_cpu)
        try:
            actual = _smoke_trace(runtime.model, inputs, device, decode_steps)
        finally:
            runtime.close()
    return {'source': reference, 'gguf': actual, 'resident_layers': resident_layers,
            'base_model_sha256': details['sha256'], 'source_revision': details['source_revision'],
            'source_file_sha256': source_hashes,
            'input_tokens_sha256': hashlib.sha256(inputs.cpu().numpy().tobytes()).hexdigest(),
            'logits_exact': reference['logits_sha256'] == actual['logits_sha256'],
            'tokens_exact': reference['generated_tokens'] == actual['generated_tokens']}
