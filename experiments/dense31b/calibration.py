"""Pin calibration records and rendered Gemma 4 token sequences."""

import hashlib
import json
from pathlib import Path
import struct

import torch

from .quantization import quantize_projection


def calibrate_mlp_layerwise(runtime, batches, store, *, device='cpu', progress=None):
    settings = store.manifest['settings']
    required = {'group', 'tile_width', 'row_chunk', 'damp', 'seed', 'tokenized_sha256'}
    if set(settings) != required:
        raise ValueError('invalid pinned quantization settings')
    if not batches or any(batch['input_ids'].shape[0] != 1 or not bool(batch['attention_mask'].all()) for batch in batches):
        raise ValueError('calibration requires unpadded single-record batches')
    if tokenized_sha256(batch['input_ids'][0].tolist() for batch in batches) != settings['tokenized_sha256']:
        raise ValueError('calibration token hash differs from manifest')
    count = runtime.model.config.num_hidden_layers
    completed = store.completed_layers
    if completed != list(range(len(completed))) or len(completed) > count:
        raise ValueError('invalid completed layer inventory')
    state = runtime.prepare_layerwise(batches)
    names = ('gate_proj', 'up_proj', 'down_proj')
    for layer in range(count):
        prefix = f'model.language_model.layers.{layer}.mlp.'
        if layer in completed:
            values = store.load_layer(layer)
            if set(values) != {prefix + name + '.weight' for name in names}:
                raise ValueError('incomplete MLP delta layer')
            for name in names:
                codes, scales, signs, group = values[prefix + name + '.weight']
                runtime.replace_projection(layer, name, codes, scales, signs, group=group)
        else:
            captured = runtime.capture_layerwise(state, layer, names[:2])
            values = {}
            for index, name in enumerate(names):
                if name == 'down_proj':
                    captured = runtime.capture_layerwise(state, layer, (name,))
                if name not in captured or not captured[name]:
                    raise ValueError('missing calibration activations')
                key = prefix + name + '.weight'
                samples = captured[name]
                codes, scales, signs = quantize_projection(runtime.read_tensor(key), lambda: iter(samples),
                    group=settings['group'], tile_width=settings['tile_width'], row_chunk=settings['row_chunk'],
                    damp=settings['damp'], seed=settings['seed'] + layer * 3 + index, device=device)
                values[key] = (codes, scales, signs, settings['group'])
                runtime.replace_projection(layer, name, codes, scales, signs, group=settings['group'])
                if progress is not None:
                    progress({'layer': layer, 'projection': name, 'layers': count})
            store.write_layer(layer, values)
        runtime.advance_layerwise(state, layer)


def tokenized_sha256(sequences):
    digest = hashlib.sha256()
    for sequence in sequences:
        digest.update(struct.pack('<Q', len(sequence)))
        for token in sequence:
            digest.update(struct.pack('<Q', int(token)))
    return digest.hexdigest()


def calibrate_mlp(runtime, batches, store, *, device='cpu', progress=None):
    methods = ('prepare_layerwise', 'capture_layerwise', 'advance_layerwise')
    if all(callable(getattr(runtime, name, None)) for name in methods):
        return calibrate_mlp_layerwise(runtime, batches, store, device=device, progress=progress)
    settings = store.manifest['settings']
    required = {'group', 'tile_width', 'row_chunk', 'damp', 'seed', 'tokenized_sha256'}
    if (set(settings) != required or not isinstance(settings['tokenized_sha256'], str)
            or len(settings['tokenized_sha256']) != 64
            or any(char not in '0123456789abcdef' for char in settings['tokenized_sha256'])):
        raise ValueError('invalid pinned quantization settings')
    if not batches or any(batch['input_ids'].shape[0] != 1 or not bool(batch['attention_mask'].all())
                          for batch in batches):
        raise ValueError('calibration requires unpadded single-record batches')
    actual_token_hash = tokenized_sha256(batch['input_ids'][0].tolist() for batch in batches)
    if actual_token_hash != settings['tokenized_sha256']:
        raise ValueError('calibration token hash differs from manifest')
    layer_count = runtime.model.config.num_hidden_layers
    if len(store.completed_layers) > layer_count:
        raise ValueError('delta has too many layers')
    projections = ('gate_proj', 'up_proj', 'down_proj')
    for layer in store.completed_layers:
        stored = store.load_layer(layer)
        prefix = f'model.language_model.layers.{layer}.mlp.'
        if set(stored) != {prefix + name + '.weight' for name in projections}:
            raise ValueError('incomplete MLP delta layer')
        for name in projections:
            codes, scales, signs, group = stored[prefix + name + '.weight']
            runtime.replace_projection(layer, name, codes, scales, signs, group=group)
    for layer in range(len(store.completed_layers), layer_count):
        captured = runtime.capture_inputs(layer, projections[:2], batches)
        layer_values = {}
        prefix = f'model.language_model.layers.{layer}.mlp.'
        for index, name in enumerate(projections):
            if name == 'down_proj':
                captured = runtime.capture_inputs(layer, ('down_proj',), batches)
            name_full = prefix + name + '.weight'
            if name not in captured or not captured[name]:
                raise ValueError(f'missing calibration activations for {name_full}')
            weight = runtime.read_tensor(name_full)
            samples = captured[name]
            codes, scales, signs = quantize_projection(
                weight, lambda: iter(samples), group=settings['group'], tile_width=settings['tile_width'],
                seed=settings['seed'] + layer * len(projections) + index,
                row_chunk=settings['row_chunk'], device=device, damp=settings['damp'])
            group = settings['group']
            layer_values[name_full] = (codes, scales, signs, group)
            runtime.replace_projection(layer, name, codes, scales, signs, group=group)
            if progress is not None:
                progress({'layer': layer, 'projection': name, 'layers': layer_count})
        store.write_layer(layer, layer_values)


def load_calibration(path, tokenizer, *, max_tokens=2048, batch_size=1):
    if type(max_tokens) is not int or max_tokens <= 0 or type(batch_size) is not int or batch_size <= 0:
        raise ValueError('invalid calibration batching settings')
    raw = Path(path).read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    if len(rows) != 64:
        raise ValueError('exactly 64 calibration records are required')
    ids = [row.get('id') for row in rows]
    if any(not isinstance(item, str) or not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError('missing or duplicate calibration ID')
    domains = ('math', 'code', 'ko', 'en')
    if any(sum(row.get('domain') == domain for row in rows) != 16 for domain in domains):
        raise ValueError('calibration domains must each have 16 records')
    records, sequences = [], []
    for row in rows:
        messages = row.get('messages')
        if (not isinstance(messages, list) or len(messages) != 2
                or [message.get('role') for message in messages] != ['user', 'assistant']
                or any(not isinstance(message.get('content'), str) or not message['content'] for message in messages)
                or not isinstance(messages[1].get('reasoning_content'), str)
                or not messages[1]['reasoning_content']):
            raise ValueError('calibration records require user, reasoning and assistant text')
        prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=True)
        if not isinstance(prompt, str) or not isinstance(full, str) or not full.startswith(prompt):
            raise ValueError('chat template does not preserve assistant generation prefix')
        reason = messages[1]['reasoning_content']
        if any(marker in reason for marker in ('<|channel>', '<channel|>', '<turn|>')):
            raise ValueError('reasoning contains reserved chat markers')
        rendered = prompt + '<|channel>thought\n' + reason + '\n<channel|>' + full[len(prompt):]
        tokens = tokenizer(rendered, add_special_tokens=False)['input_ids']
        if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError('tokenizer returned invalid calibration tokens')
        if len(tokens) > max_tokens:
            raise ValueError(f'calibration record {row["id"]} exceeds {max_tokens} tokens')
        records.append({'id': row['id'], 'domain': row['domain'], 'tokens': len(tokens)})
        sequences.append(tokens)
    batches = []
    for start in range(0, len(sequences), batch_size):
        selected = sequences[start:start + batch_size]
        width = max(map(len, selected))
        pad = tokenizer.pad_token_id
        if pad is None:
            raise ValueError('tokenizer has no pad token')
        input_ids = torch.full((len(selected), width), pad, dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        for index, sequence in enumerate(selected):
            input_ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention[index, :len(sequence)] = 1
        batches.append({'input_ids': input_ids, 'attention_mask': attention})
    return {'source_sha256': source_sha256, 'tokenized_sha256': tokenized_sha256(sequences),
            'records': records, 'batches': batches}
