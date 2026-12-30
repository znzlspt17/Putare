"""Gemma 4 텍스트 텐서를 스트리밍해 읽기 전용 GGUF로 보존한다."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct

from moe_prune.gguf import GGUF, sha256

PREFIX = 'model.language_model.'
ARCH = 'putare_dense_gemma4'
TYPES = {'BF16': (30, 2), 'F16': (1, 2), 'F32': (0, 4), 'I8': (24, 1), 'U8': (24, 1)}
ASSETS = ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
          'chat_template.jinja', 'special_tokens_map.json', 'added_tokens.json')
CHUNK = 4 * 1024 * 1024
PINNED_REVISION = '9a79cd9d55dd1f489153dc0de0f0a5d5985a6e42'
PINNED_SHARDS = {
    'model-00001-of-00002.safetensors': 'eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa',
    'model-00002-of-00002.safetensors': '018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10',
}
PINNED_ASSETS = {
    'config.json': 'e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1',
    'generation_config.json': 'd4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de',
    'tokenizer.json': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f',
    'tokenizer_config.json': '90c3a3ba5bf53818383a58e1a776cbcacd2a038d4812eaa373e1522f2d06f3df',
    'chat_template.jinja': '36e3a42e5cf14cd0020e72d92e1fdd9970f59b82170e421f0cbe1bb42bead3f0',
}


def _string(value):
    data = value.encode('utf-8')
    return struct.pack('<Q', len(data)) + data


def _source_tensors(path):
    size = path.stat().st_size
    with path.open('rb') as stream:
        head = stream.read(8)
        if len(head) != 8:
            raise ValueError('truncated safetensors header')
        length = struct.unpack('<Q', head)[0]
        if length > 100_000_000 or length > size - 8:
            raise ValueError('invalid safetensors header')
        header = json.loads(stream.read(length))
    base = 8 + length
    intervals = []
    for name, info in header.items():
        if name == '__metadata__':
            continue
        dtype, shape, offsets = info['dtype'], info['shape'], info['data_offsets']
        if dtype not in TYPES or not 1 <= len(shape) <= 4 or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f'unsupported tensor {name}')
        start, end = offsets
        if type(start) is not int or type(end) is not int or start < 0 or end < start or end - start != math.prod(shape) * TYPES[dtype][1] or base + end > size:
            raise ValueError(f'invalid tensor bounds {name}')
        intervals.append((start, end))
        if name.startswith(PREFIX):
            yield dict(name=name, dtype=dtype, shape=shape, path=path, start=base + start, size=end - start)
    end = 0
    for start, next_end in sorted(intervals):
        if start != end:
            raise ValueError('overlapping or incomplete safetensors ranges')
        end = next_end
    if end != size - base:
        raise ValueError('unexpected safetensors trailing data')


def _copy_tensor(item, output=None):
    digest = hashlib.sha256()
    with item['path'].open('rb') as stream:
        stream.seek(item['start'])
        remaining = item['size']
        while remaining:
            data = stream.read(min(remaining, CHUNK))
            if not data:
                raise ValueError('truncated tensor data')
            digest.update(data)
            if output is not None:
                output.write(data)
            remaining -= len(data)
    return digest.hexdigest()


def convert(source, destination, revision=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('destination exists')
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    if 'text_config' not in config or config['text_config'].get('enable_moe_block', False):
        raise ValueError('expected dense Gemma 4 text config')
    shards = sorted(source.glob('*.safetensors'))
    if not shards:
        raise ValueError('no safetensors shards')
    tensors = [item for path in shards for item in _source_tensors(path)]
    names = [item['name'] for item in tensors]
    if len(set(names)) != len(names) or PREFIX + 'embed_tokens.weight' not in names:
        raise ValueError('missing or duplicate text tensors')
    import torch
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    text_config = Gemma4TextConfig.from_dict(config['text_config'])
    with torch.device('meta'):
        model = Gemma4ForCausalLM(text_config)
    expected = {PREFIX + name.removeprefix('model.'): list(value.shape)
                for name, value in model.state_dict().items() if name != 'lm_head.weight'}
    if {item['name']: item['shape'] for item in tensors} != expected:
        raise ValueError('text tensor inventory or dimensions differ from configuration')
    assets, asset_hashes = {}, {}
    for name in ASSETS:
        path = source / name
        if path.is_file():
            if path.stat().st_size > 100_000_000:
                raise ValueError('asset is too large')
            raw = path.read_bytes()
            assets[name] = raw.decode('utf-8')
            asset_hashes[name] = hashlib.sha256(raw).hexdigest()
    if revision is not None and (not isinstance(revision, str) or len(revision) != 40
                                 or any(char not in '0123456789abcdef' for char in revision)):
        raise ValueError('invalid source revision')
    inventory = {item['name']: {'dtype': item['dtype'], 'sha256': _copy_tensor(item)} for item in tensors}
    sources = {path.name: sha256(path) for path in shards}
    sources.update(asset_hashes)
    if revision == PINNED_REVISION:
        if {path.name: sources[path.name] for path in shards} != PINNED_SHARDS:
            raise ValueError('source weights do not match the pinned model revision')
        if {name: asset_hashes.get(name) for name in PINNED_ASSETS} != PINNED_ASSETS:
            raise ValueError('source assets do not match the pinned model revision')
    metadata = {'general.architecture': ARCH, 'putare_dense.version': '1',
                'putare_dense.assets': json.dumps(assets, ensure_ascii=False),
                'putare_dense.tensors': json.dumps(inventory, sort_keys=True),
                'putare_dense.sources': json.dumps(sources, sort_keys=True),
                'putare_dense.source_revision': revision or ''}
    header = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(metadata)))
    for key, value in metadata.items():
        header += _string(key) + struct.pack('<I', 8) + _string(value)
    offset = 0
    for item in tensors:
        offset += -offset % 32
        item['offset'] = offset
        shape = item['shape']
        header += _string(item['name']) + struct.pack('<I', len(shape))
        header += struct.pack('<' + 'Q' * len(shape), *reversed(shape))
        header += struct.pack('<IQ', TYPES[item['dtype']][0], offset)
        offset += item['size']
    created = False
    try:
        with destination.open('xb') as stream:
            created = True
            stream.write(header)
            stream.write(bytes(-stream.tell() % 32))
            base = stream.tell()
            for item in tensors:
                stream.write(bytes(base + item['offset'] - stream.tell()))
                if _copy_tensor(item, stream) != inventory[item['name']]['sha256']:
                    raise ValueError('source changed during conversion')
            stream.flush()
            os.fsync(stream.fileno())
        result = inspect(destination, verify=True)
        result['gguf_sha256'] = result['sha256']
        return result
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise


def inspect(path, verify=False):
    path = Path(path)
    model = GGUF(path)
    if model.metadata.get('general.architecture') != ARCH or model.metadata.get('putare_dense.version') != '1':
        raise ValueError('unsupported dense GGUF')
    inventory = json.loads(model.metadata['putare_dense.tensors'])
    if set(inventory) != {item.name for item in model.tensors}:
        raise ValueError('tensor inventory mismatch')
    assets = json.loads(model.metadata['putare_dense.assets'])
    result = {}
    for tensor in model.tensors:
        info = inventory[tensor.name]
        dtype = info['dtype']
        if dtype not in TYPES or TYPES[dtype][0] != tensor.kind:
            raise ValueError('tensor dtype mismatch')
        item = dict(path=path, start=model.data_offset + tensor.offset, size=tensor.nbytes,
                    shape=list(reversed(tensor.shape)), dtype=dtype)
        if verify and _copy_tensor(item) != info['sha256']:
            raise ValueError(f'tensor hash mismatch: {tensor.name}')
        result[tensor.name] = {**item, 'sha256': info['sha256']}
    return {'sha256': sha256(path), 'tensors': result, 'assets': assets,
            'sources': json.loads(model.metadata.get('putare_dense.sources', '{}')),
            'source_revision': model.metadata.get('putare_dense.source_revision', ''),
            'quantized': json.loads(model.metadata.get('putare_dense.quantized', '{}'))}


def materialize(base, delta, destination, quality):
    destination = Path(destination)
    if destination.suffix != '.pending':
        raise ValueError('materialized model must use a .pending destination')
    from .delta import DeltaStore
    from .evaluation import validate_acceptance

    base, delta, destination = Path(base).resolve(), Path(delta).resolve(), Path(destination).resolve()
    if destination.exists() or destination == base:
        raise FileExistsError('destination already exists')
    original = inspect(base, verify=True)
    approved = validate_acceptance(quality, original['sha256'], sha256(delta / 'manifest.json'))
    if approved.get('runtime_sha256') != sha256(Path(__file__).with_name('runtime.py')):
        raise ValueError('quality receipt runtime differs')
    if original['quantized']:
        raise ValueError('expected an unmodified baseline')
    manifest = json.loads((delta / 'manifest.json').read_text(encoding='utf-8'))
    store = DeltaStore.open(delta, base, manifest['calibration_sha256'], manifest['settings'])
    config = json.loads(original['assets']['config.json'])['text_config']
    if store.completed_layers != list(range(config['num_hidden_layers'])):
        raise ValueError('all dense layers must be present before materialization')
    replacements = {}
    quantized = {}
    for layer in store.completed_layers:
        record = store.manifest['layers'][str(layer)]
        expected = {f'{PREFIX}layers.{layer}.mlp.{name}.weight' for name in ('gate_proj', 'up_proj', 'down_proj')}
        if set(record['tensors']) != expected:
            raise ValueError('invalid delta projection inventory')
        payload = delta / record['file']
        fields = {item['name']: item for item in _source_tensors(payload)}
        for name, spec in record['tensors'].items():
            shape = original['tensors'][name]['shape']
            if spec['codes']['shape'] != [shape[0], shape[1] // 4] or spec['signs']['shape'] != [shape[1]]:
                raise ValueError('delta dimensions differ from base')
            quantized[name] = {'group': spec['group']}
            for field in ('codes', 'scales', 'signs'):
                key = name + '.' + field
                item = fields[key]
                if _copy_tensor(item) != spec[field]['sha256']:
                    raise ValueError('delta tensor hash mismatch')
                replacements[key] = item
    items = []
    for name, info in original['tensors'].items():
        if name in quantized:
            items.extend(replacements[name + '.' + field] for field in ('codes', 'scales', 'signs'))
        else:
            items.append({'name': name, 'path': base, 'start': info['start'], 'size': info['size'],
                          'shape': info['shape'], 'dtype': info['dtype']})
    inventory = {item['name']: {'dtype': item['dtype'], 'sha256': _copy_tensor(item)} for item in items}
    metadata = {'general.architecture': ARCH, 'putare_dense.version': '1',
                'putare_dense.assets': json.dumps(original['assets'], ensure_ascii=False),
                'putare_dense.tensors': json.dumps(inventory, sort_keys=True),
                'putare_dense.sources': json.dumps(original['sources'], sort_keys=True),
                'putare_dense.source_revision': original['source_revision'],
                'putare_dense.quantized': json.dumps(quantized, sort_keys=True),
                'putare_dense.base_sha256': original['sha256']}
    header = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(items), len(metadata)))
    for key, value in metadata.items():
        header += _string(key) + struct.pack('<I', 8) + _string(value)
    offset = 0
    for item in items:
        offset += -offset % 32
        item['offset'] = offset
        shape = item['shape']
        header += _string(item['name']) + struct.pack('<I', len(shape))
        header += struct.pack('<' + 'Q' * len(shape), *reversed(shape))
        header += struct.pack('<IQ', TYPES[item['dtype']][0], offset)
        offset += item['size']
    created = False
    try:
        with destination.open('xb') as stream:
            created = True
            stream.write(header)
            stream.write(bytes(-stream.tell() % 32))
            base_offset = stream.tell()
            for item in items:
                stream.write(bytes(base_offset + item['offset'] - stream.tell()))
                if _copy_tensor(item, stream) != inventory[item['name']]['sha256']:
                    raise ValueError('source changed during materialization')
            stream.flush()
            os.fsync(stream.fileno())
        return inspect(destination, verify=True)
    except BaseException:
        if created:
            destination.unlink(missing_ok=True)
        raise
