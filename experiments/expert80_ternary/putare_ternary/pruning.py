"""Stream a multimodal Gemma checkpoint into a compact text checkpoint."""
import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prune_checkpoint(source_dir, output_dir, mapping_path):
    # 2026-11-12: 원본 shard 전체를 메모리에 올리지 않도록 tensor 단위로 복사한다.
    source, output, mapping_path = Path(source_dir), Path(output_dir), Path(mapping_path)
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    text_config = dict(config['text_config'])
    if text_config.get('model_type') != 'gemma4_text':
        raise ValueError('unsupported model type')
    index_path = source / 'model.safetensors.index.json'
    weight_map = json.loads(index_path.read_text(encoding='utf-8'))['weight_map']
    if any(not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors')
           for name in weight_map.values()):
        raise ValueError('invalid source shard filename')
    mapping = json.loads(mapping_path.read_text(encoding='utf-8'))
    count, topk = int(mapping['expert_count']), int(text_config['top_k_experts'])
    original_count, layers = int(text_config['num_experts']), int(text_config['num_hidden_layers'])
    if count < topk or mapping['top_k'] != topk:
        raise ValueError('expert count or top-k does not match the source')
    selections = {}
    for item in mapping['layers']:
        layer, ids = item['layer'], item['e80_to_original']
        if layer in selections or not isinstance(layer, int) or len(ids) != count or len(set(ids)) != count:
            raise ValueError('duplicate layer or invalid expert selection')
        if any(type(i) is not int or i < 0 or i >= original_count for i in ids):
            raise ValueError('expert id out of range')
        selections[layer] = ids
    if set(selections) != set(range(layers)):
        raise ValueError('mapping does not cover all layers')
    prefix = 'model.language_model.'
    keys = {key: 'model.' + key[len(prefix):] for key in weight_map if key.startswith(prefix)}
    selected_names = ('experts.gate_up_proj', 'experts.down_proj', 'router.proj.weight', 'router.per_expert_scale')
    hidden, intermediate = int(text_config['hidden_size']), int(text_config['moe_intermediate_size'])
    expected_shapes = {'experts.gate_up_proj': (original_count, 2 * intermediate, hidden),
                       'experts.down_proj': (original_count, hidden, intermediate),
                       'router.proj.weight': (original_count, hidden),
                       'router.per_expert_scale': (original_count,)}
    for layer in range(layers):
        for name in selected_names:
            if prefix + f'layers.{layer}.' + name not in keys:
                raise ValueError(f'missing required tensor in layer {layer}: {name}')
    if not keys or len(set(keys.values())) != len(keys):
        raise ValueError('invalid text tensor index')
    run = {'mapping_sha256': _sha(mapping_path), 'source_config_sha256': _sha(source / 'config.json'),
           'source_index_sha256': _sha(index_path)}
    generation_config = source / 'generation_config.json'
    if generation_config.is_file():
        # 2026-11-13: generation_config는 top-level 모델 config보다 종료 토큰이 더 많을 수 있다.
        # 입력 지문에 포함해야 이전 실험과 다른 생성 규칙을 같은 checkpoint로 재사용하지 않는다.
        run['source_generation_config_sha256'] = _sha(generation_config)
    def atomic_json(filename, data):
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output, delete=False) as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, filename)
    run_file = output / 'pruning-run.json'
    if output.exists():
        if not run_file.is_file():
            raise FileExistsError(f'output exists without pruning run metadata: {output}')
        if json.loads(run_file.read_text(encoding='utf-8')) != run:
            raise ValueError('pruning input fingerprint mismatch')
    else:
        output.mkdir(parents=True)
        atomic_json(run_file, run)
    for name in ('eos_token_id', 'bos_token_id', 'pad_token_id', 'decoder_start_token_id', 'forced_bos_token_id', 'forced_eos_token_id'):
        if config.get(name) is not None:
            text_config[name] = config[name]
    text_config.update({'num_experts': count, 'architectures': ['Gemma4ForCausalLM']})
    atomic_json(output / 'config.json', text_config)
    if generation_config.is_file():
        data = generation_config.read_bytes()
        with tempfile.NamedTemporaryFile(mode='wb', dir=output, delete=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, output / 'generation_config.json')
        if _sha(output / 'generation_config.json') != run['source_generation_config_sha256']:
            raise IOError('generation config copy hash mismatch')
    output_map, hashes, source_hashes, total_size = {}, {}, {}, 0
    resumed_tensors = 0
    total = len(keys)
    from .progress import report
    for number, (old, new) in enumerate(sorted(keys.items()), 1):
        # 2026-11-12: 원본 전문가 순서를 재배열하지 않고 manifest가 지정한 순서 그대로 보존한다.
        with safe_open(str(source / weight_map[old]), framework='pt', device='cpu') as shard:
            tensor = shard.get_tensor(old)
        parts = old[len(prefix):].split('.')
        suffix = '.'.join(parts[2:])
        if len(parts) >= 4 and parts[0] == 'layers' and suffix in selected_names:
            if tuple(tensor.shape) != expected_shapes[suffix] or tensor.dtype != torch.bfloat16:
                raise ValueError(f'invalid expert shape or dtype: {old}')
        source_hashes[old] = hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).numpy())).hexdigest()
        marker = output / f'pruning-tensor-{number:05d}.json'
        if marker.exists():
            record = json.loads(marker.read_text(encoding='utf-8'))
            # 2026-11-12: 같은 바이트의 shape 또는 dtype 변조도 재개 전에 감지한다.
            if not {'output_shape', 'output_dtype', 'file_sha256'} <= record.keys():
                raise ValueError(f'unsupported legacy tensor checkpoint: {old}')
            filename = record['file']
            if Path(filename).name != filename or record.get('source') != old or record.get('output') != new:
                raise ValueError(f'invalid tensor checkpoint: {old}')
            if record.get('source_sha256') != source_hashes[old] or not (output / filename).is_file():
                raise ValueError(f'changed source or missing output tensor: {old}')
            if _sha(output / filename) != record['file_sha256']:
                raise ValueError(f'corrupt saved tensor: {old}')
            with safe_open(str(output / filename), framework='pt', device='cpu') as saved:
                if saved.keys() != [new]:
                    raise ValueError(f'invalid saved tensor key: {old}')
                restored = saved.get_tensor(new)
            expected_shape = list(tensor.shape)
            if len(parts) >= 4 and parts[0] == 'layers' and suffix in selected_names:
                expected_shape[0] = count
            if (list(restored.shape) != expected_shape or list(restored.shape) != record['output_shape']
                    or str(restored.dtype) != str(tensor.dtype) or str(restored.dtype) != record['output_dtype']):
                raise ValueError(f'corrupt saved tensor: {old}')
            restored_hash = hashlib.sha256(memoryview(restored.contiguous().view(torch.uint8).numpy())).hexdigest()
            if restored_hash != record['output_sha256']:
                raise ValueError(f'corrupt saved tensor: {old}')
            output_map[new], hashes[new] = filename, restored_hash
            total_size += restored.numel() * restored.element_size()
            resumed_tensors += 1
            report('task_progress', completed_tensors=number, total_tensors=total)
            continue
        if len(parts) >= 4 and parts[0] == 'layers' and '.'.join(parts[2:]) in selected_names:
            layer = int(parts[1])
            if tensor.shape[0] != original_count:
                raise ValueError(f'invalid expert axis: {old}')
            tensor = tensor.index_select(0, torch.tensor(selections[layer], dtype=torch.long))
        tensor = tensor.contiguous()
        total_size += tensor.numel() * tensor.element_size()
        from .artifacts import require_free_space
        require_free_space(output, tensor.numel() * tensor.element_size() + 2 * 1024 * 1024, context='BF16 expert shard')
        filename = f'model-{number:05d}-of-{total:05d}-{uuid.uuid4().hex}.safetensors'
        save_file({new: tensor}, str(output / filename), metadata={'format': 'pt'})
        with (output / filename).open('r+b') as stream:
            os.fsync(stream.fileno())
        output_map[new] = filename
        hashes[new] = hashlib.sha256(memoryview(tensor.view(torch.uint8).numpy())).hexdigest()
        atomic_json(marker, {'source': old, 'output': new, 'file': filename,
                             'source_sha256': source_hashes[old], 'output_sha256': hashes[new],
                             'output_shape': list(tensor.shape), 'output_dtype': str(tensor.dtype),
                             'file_sha256': _sha(output / filename)})
        report('task_progress', completed_tensors=number, total_tensors=total)
    atomic_json(output / 'model.safetensors.index.json', {'metadata': {'total_size': total_size}, 'weight_map': output_map})
    manifest = {**run, 'source_tensor_sha256': source_hashes, 'tensor_sha256': hashes,
                'resumed_tensors': resumed_tensors}
    atomic_json(output / 'pruning-manifest.json', manifest)
    return manifest
