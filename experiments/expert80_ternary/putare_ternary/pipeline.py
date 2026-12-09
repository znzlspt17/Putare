"""Stage orchestration and resumable experiment artifacts."""
import json
import platform
from pathlib import Path

from .artifacts import RunState, atomic_torch_save, atomic_write_json, run_identity, sha256_file, storage_path, require_free_space, tensor_payload_bytes, StorageSpaceError
from .data import iter_source, read_jsonl, validate_splits

STAGES = ('preflight', 'download', 'prune', 'data', 'traces', 'quantize', 'teacher-cache', 'evaluate', 'distill', 'export', 'verify')


def _data_stage(config, root):
    # 2026-11-12: 입력 파일 자체의 해시를 보존하여 같은 경로의 데이터 교체를 재개 시 감지한다.
    specs = config['data']
    if set(specs) != {'train', 'calibration', 'dev', 'final'}:
        raise ValueError('data must define train, calibration, dev and final')
    inputs = {'exclusions': sha256_file(config['exclusions_path'])}
    records = {}
    for split, sources in specs.items():
        records[split] = []
        for source in sources:
            if 'path' in source:
                path = Path(source['path'])
                inputs[str(path.resolve())] = sha256_file(path)
            domain = source['domain']
            if domain not in ('math', 'code'):
                raise ValueError('domain must be math or code')
            for item in iter_source(source, storage_path(root, config, 'cache') / 'datasets'):
                item = dict(item)
                if item.get('domain', domain) != domain:
                    raise ValueError('source and record domain disagree')
                item['domain'] = domain
                if not isinstance(item.get('answer'), str) or not item['answer'].strip():
                    raise ValueError('records require a nonempty answer')
                records[split].append(item)
        if not records[split]:
            raise ValueError(f'empty split: {split}')
    validate_splits(records, read_jsonl(config['exclusions_path']))
    directory = root / 'data'
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for split, items in records.items():
        path = directory / (split + '.json')
        atomic_write_json(path, items)
        outputs.append(path)
    manifest = directory / 'manifest.json'
    atomic_write_json(manifest, {'inputs': inputs, 'sources': specs, 'counts': {name: len(items) for name, items in records.items()}})
    return outputs + [manifest]


def _check_data_inputs(config, root):
    manifest = json.loads((root / 'data' / 'manifest.json').read_text(encoding='utf-8'))
    for path, expected in manifest['inputs'].items():
        actual_path = config['exclusions_path'] if path == 'exclusions' else path
        if not Path(actual_path).is_file() or sha256_file(actual_path) != expected:
            raise ValueError(f'input file changed: {path}; use a new run directory')


def _trace_stage(config, root, state):
    from transformers import AutoTokenizer
    from .data import balance_trace_tokens
    from .modeling_putare import load_bf16
    from .training import generate_trace
    from .generation import validate_trace_policy, trace_fingerprint, source_row_fingerprint, item_seed, assess_trace_quality, select_traces
    for dependency in ('data', 'prune'):
        if not state.is_complete(dependency):
            raise ValueError(f'traces requires completed {dependency}')
    generation, quality = config.get('teacher_generation'), config.get('trace_quality')
    if (generation is None) != (quality is None):
        raise ValueError('teacher_generation and trace_quality must be configured together')
    if generation is not None:
        validate_trace_policy(generation, quality)
    model = load_bf16(storage_path(root, config, 'prune'), device=config.get('device', 'cpu'))
    if config.get('fixture_mode') and hasattr(model, 'config'):
        model.config._experts_implementation = 'eager'
    tokenizer = AutoTokenizer.from_pretrained(storage_path(root, config, 'download'), local_files_only=True, token=False)
    directory = root / 'traces'
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / 'progress.json'
    progress = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
    quality_path = directory / 'quality-report.json'
    quality_records = []
    outputs = []
    for split in ('train', 'calibration'):
        rows = json.loads((root / 'data' / (split + '.json')).read_text(encoding='utf-8'))
        traces = []
        for number, row in enumerate(rows):
            from .progress import current_progress
            reporter = current_progress()
            if reporter:
                reporter.context = {'split': split, 'item': number + 1, 'total': len(rows)}
                reporter.emit('item_started', force=True)
            name = f'{split}-{number:06d}.json'
            path = directory / name
            fingerprint = trace_fingerprint(generation, quality, row['prompt'], split, number) if generation is not None else None
            seed = item_seed(generation['seed'], split, number) if generation is not None else None
            if name in progress:
                if not path.is_file() or sha256_file(path) != progress[name]:
                    raise ValueError(f'trace hash mismatch: {name}')
                trace = json.loads(path.read_text(encoding='utf-8'))
                if generation is not None and (trace.get('generation_fingerprint') != fingerprint or trace.get('generation_seed') != seed
                                               or trace.get('source_row_sha256') != source_row_fingerprint(row)):
                    raise ValueError(f'trace generation fingerprint mismatch: {name}; use a new run')
            else:
                if generation is None:
                    trace = generate_trace(model, tokenizer, row['prompt'])
                else:
                    trace = generate_trace(model, tokenizer, row['prompt'], generation, item_seed=seed)
                    trace['generation_fingerprint'] = fingerprint
                    trace['generation_seed'] = seed
                    trace['source_row_sha256'] = source_row_fingerprint(row)
                    # 2026-11-13: 로컬 모델 캐시가 사라진 뒤에도 전체 생성 결과를 DB에 복원한다.
                    trace['response_text'] = tokenizer.decode(trace['input_ids'][trace['prompt_tokens']:],
                                                               skip_special_tokens=False,
                                                               clean_up_tokenization_spaces=False)
                trace['domain'] = row['domain']
                trace['trace_id'] = name
                atomic_write_json(path, trace)
                progress[name] = sha256_file(path)
                atomic_write_json(progress_path, progress)
            if generation is not None:
                result = assess_trace_quality(trace, tokenizer, quality)
                # 2026-11-13: 원본 trace는 그대로 두고 판정과 원본 해시를 별도 보존한다.
                trace = {**trace, 'accepted': result['accepted']}
                quality_records.append({'trace_id': name, 'split': split, 'sha256': progress[name],
                                        'generation_fingerprint': fingerprint, 'generation_seed': seed,
                                        'generated_tokens': trace['generated_tokens'],
                                        'stop_reason': trace['stop_reason'], **result})
                atomic_write_json(quality_path, {'teacher_generation': generation, 'trace_quality': quality,
                                                 'records': quality_records})
            from .progress import current_progress
            reporter = current_progress()
            if reporter:
                quality_progress = {'accepted': result['accepted'], 'exclusion_reasons': result['reasons']} if generation is not None else {}
                reporter.emit('item_finished', force=True, split=split, item=number + 1, total=len(rows), prompt_tokens=trace.get('prompt_tokens'), generated_tokens=trace.get('generated_tokens'), generation_budget=trace.get('generation_budget'), **quality_progress)
            # 2026-11-13: 원문은 개별 raw에 보존하며 대형 학습용 묶음에 복제하지 않는다.
            traces.append({k: v for k, v in trace.items() if k != 'response_text'})
            outputs.append(path)
        if generation is not None:
            traces = select_traces(traces)
            kept_indices = {trace['trace_id']: index for index, trace in enumerate(traces)}
            for entry in quality_records:
                if entry['split'] == split:
                    entry['consolidated_index'] = kept_indices.get(entry['trace_id'])
            atomic_write_json(quality_path, {'teacher_generation': generation, 'trace_quality': quality,
                                             'records': quality_records})
            if not traces:
                raise ValueError(f'no accepted {split} traces; inspect quality-report.json')
        if split == 'train':
            traces = balance_trace_tokens(traces)
        path = directory / (split + '.json')
        atomic_write_json(path, traces)
        outputs.append(path)
    outputs.append(progress_path)
    if generation is not None:
        outputs.append(quality_path)
    return outputs


def _teacher_cache_stage(config, root, state):
    import torch
    from .modeling_putare import load_bf16
    from .training import chunked_teacher_cache, dust_teacher_cache
    from .sequence import decoder_hidden
    if not state.is_complete('traces'):
        raise ValueError('teacher-cache requires completed traces')
    rows = json.loads((root / 'traces/train.json').read_text(encoding='utf-8'))
    directory = root / 'teacher-cache'
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / 'progress.json'
    progress = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
    outputs = []
    model = None
    from .sequence import full_sequence
    # 2026-11-12: 교사와 학생이 같은 전체 prefix를 보도록 trace당 cache 하나를 만든다.
    for number, row in enumerate(rows):
        from .progress import current_progress, report
        reporter = current_progress()
        if reporter:
            reporter.context = {'item': number + 1, 'total': len(rows)}
        report('task_progress', sequence_tokens=len(row['input_ids']), processed_tokens=0, total_tokens=len(row['input_ids']) - 1)
        if not any(row['loss_mask'][1:]):
            continue
        name = f'train-{number:06d}-000000.pt'
        path = directory / name
        if name in progress:
            if not path.is_file() or sha256_file(path) != progress[name]:
                raise ValueError(f'teacher cache hash mismatch: {name}')
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if config.get('distillation_method') == 'dust' and (saved.get('teacher_format') != 'openbonsai_fp16_logp_v1' or saved.get('log_probabilities', torch.empty(0)).dtype != torch.float16):
                raise ValueError('Dust teacher cache format mismatch; use a new run')
            if (saved.get('head_strategy') != 'token_chunked_exact_v1' or saved.get('context_policy') != 'full_sequence' or saved.get('start') != 0
                    or saved.get('end') != len(row['input_ids'])
                    or saved.get('input_ids', torch.empty(0)).tolist() != [row['input_ids']]):
                raise ValueError('legacy teacher cache requires a new run')
        else:
            if model is None:
                model = load_bf16(storage_path(root, config, 'prune'), device=config.get('device', 'cuda'))
                if config.get('fixture_mode') and hasattr(model, 'config'):
                    model.config._experts_implementation = 'eager'
            block = full_sequence(row, row.get('trace_id', f'train-{number:06d}.json'), model)
            tokens = torch.tensor([block['input_ids']], device=model.device)
            attention = torch.tensor([block['attention_mask']], device=model.device)
            loss_mask = torch.tensor([block['loss_mask']], device=model.device)
            with torch.no_grad():
                hidden = decoder_hidden(model, tokens, attention)
                cache_fn = dust_teacher_cache if config.get('distillation_method') == 'dust' else chunked_teacher_cache
                cache = cache_fn(model, hidden, tokens, attention, loss_mask,
                                              min(config.get('topk', 64), model.lm_head.out_features), config.get('lm_head_token_chunk_size', 128))
            cache = {key: value.cpu() for key, value in cache.items()}
            cache.update(input_ids=tokens.cpu(), attention_mask=attention.cpu(), domain=row['domain'],
                         trace_id=block['trace_id'], start=block['start'], end=block['end'], coverage_hash=block['coverage_hash'], context_policy='full_sequence', head_strategy='token_chunked_exact_v1', precision_strategy='head_native_probability_fp32', lm_head_token_chunk_size=config.get('lm_head_token_chunk_size', 128))
            if config.get('distillation_method') == 'dust':
                cache['teacher_format'] = 'openbonsai_fp16_logp_v1'
            atomic_torch_save(path, cache)
            progress[name] = sha256_file(path)
            atomic_write_json(progress_path, progress)
        from .progress import current_progress
        reporter = current_progress()
        if reporter:
            reporter.emit('item_finished', force=True, item=number + 1, total=len(rows), sequence_tokens=len(row['input_ids']), processed_tokens=len(row['input_ids']) - 1, total_tokens=len(row['input_ids']) - 1)
        outputs.append(path)
    if not outputs:
        raise ValueError('teacher cache contains no valid tokens')
    outputs.append(progress_path)
    return outputs


def _distill_stage(config, root, state):
    if config.get('distillation_method') == 'dust':
        from .dust_pipeline import dust_distill_stage
        return dust_distill_stage(config, root, state)
    if config.get('distillation_method', 'backprop') != 'backprop':
        raise ValueError('unknown distillation method')
    import os
    import random
    import shutil
    import time
    import torch
    from .modeling_putare import PutareForCausalLM
    from .training import configure_scale_training, gptq_fingerprint, load_checkpoint, save_checkpoint, chunked_distillation_backward
    from .sequence import decoder_hidden
    for dependency in ('quantize', 'teacher-cache'):
        if not state.is_complete(dependency):
            raise ValueError(f'distill requires completed {dependency}')
    if config.get('microbatch_size', 1) != 1:
        raise ValueError('only microbatch_size=1 is currently supported')
    # 2026-11-12: 이전 블록 cache가 섞이면 전체 문맥 학습이라는 계약이 깨진다.
    cache_dir = root / 'teacher-cache'
    cache_progress = json.loads((cache_dir / 'progress.json').read_text(encoding='utf-8'))
    traces = json.loads((root / 'traces/train.json').read_text(encoding='utf-8'))
    expected = {f'train-{i:06d}-000000.pt' for i, row in enumerate(traces) if any(row['loss_mask'][1:])}
    if not expected or set(cache_progress) != expected or {p.name for p in cache_dir.glob('train-*.pt')} != expected:
        raise ValueError('teacher cache set does not match full traces')
    caches = [cache_dir / name for name in sorted(expected)]
    if any(sha256_file(path) != cache_progress[path.name] for path in caches):
        raise ValueError('teacher cache hash mismatch')
    seed = int(config.get('seed', 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = PutareForCausalLM.from_pretrained(root / 'quantize', local_files_only=True).to(config.get('device', 'cuda'))
    model.train()
    optimizer = configure_scale_training(model, config.get('learning_rate', 1e-3))
    epochs = config.get('epochs', 1)
    rounds = config.get('rounds', 1)
    total = len(caches) * epochs * rounds
    if total <= 0:
        raise ValueError('epochs and rounds must be positive')
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0., 1. - step / total))
    gptq = gptq_fingerprint(root / 'quantize')
    parent_path = config.get('parent_checkpoint')
    parent_hash = sha256_file(parent_path) if parent_path else gptq
    directory = root / 'distill'
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / 'progress.json'
    steps_per_round = len(caches) * epochs
    def fingerprints_for(round_index):
        parent = parent_hash if round_index == 0 else sha256_file(directory / f'round-{round_index:03d}.pt')
        return {'gptq': gptq, 'parent': parent}
    curve_path = directory / 'curve.jsonl'
    def commit_curve(curve):
        if curve_path.exists():
            with curve_path.open(encoding='utf-8') as stream:
                for line in stream:
                    prior = json.loads(line)
                    if prior['step'] == curve['step']:
                        if prior != curve:
                            raise ValueError('curve checkpoint mismatch')
                        return
        with curve_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(curve) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    position = 0
    cumulative_tokens = 0
    elapsed = 0.0
    parent_tokens = 0
    parent_wall_sec = 0.0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding='utf-8'))
        checkpoint = directory / progress['checkpoint']
        if sha256_file(checkpoint) != progress['sha256']:
            raise ValueError('checkpoint hash mismatch')
        stored_position = progress['position']
        if stored_position <= 0 or stored_position > total:
            raise ValueError('invalid checkpoint position')
        fingerprints = fingerprints_for((stored_position - 1) // steps_per_round)
        resumed = load_checkpoint(checkpoint, model, optimizer, scheduler, fingerprints)
        if resumed.get('context_policy') != 'full_sequence' or resumed.get('head_strategy') != 'token_chunked_exact_v1':
            raise ValueError('legacy checkpoint requires a new run')
        position = resumed['position']
        if position != stored_position:
            raise ValueError('checkpoint position mismatch')
        cumulative_tokens = progress.get('cumulative_tokens', 0)
        elapsed = progress.get('wall_sec', 0.0)
        parent_tokens = progress.get('parent_tokens', 0)
        parent_wall_sec = progress.get('parent_wall_sec', 0.0)
        if 'curve' in progress:
            commit_curve(progress['curve'])
    elif parent_path:
        parent_state = torch.load(parent_path, map_location='cpu', weights_only=True)
        if parent_state.get('progress', {}).get('context_policy') != 'full_sequence' or parent_state.get('progress', {}).get('head_strategy') != 'token_chunked_exact_v1':
            raise ValueError('legacy parent checkpoint requires full-sequence training')
        if parent_state['fingerprints']['gptq'] != gptq:
            raise ValueError('parent GPTQ fingerprint mismatch')
        parent_progress = load_checkpoint(parent_path, model, optimizer, scheduler, parent_state['fingerprints'])
        parent_tokens = parent_progress['parent_tokens'] + parent_progress['cumulative_tokens']
        parent_wall_sec = parent_progress['parent_wall_sec'] + parent_progress['wall_sec']
        for group in optimizer.param_groups:
            group['lr'] = config.get('learning_rate', 1e-3)
            group['initial_lr'] = group['lr']
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0., 1. - step / total))
    device = next(model.parameters()).device
    elapsed_before_session = elapsed
    session_started = time.monotonic()
    for index in range(position, total):
        cache = torch.load(caches[index % len(caches)], map_location=device, weights_only=True)
        if cache.get('context_policy') != 'full_sequence' or cache.get('head_strategy') != 'token_chunked_exact_v1':
            raise ValueError('legacy teacher cache requires a new run')
        from .sequence import full_sequence
        row_index = int(caches[index % len(caches)].name.split('-')[1])
        row = traces[row_index]
        block = full_sequence(row, row.get('trace_id', f'train-{row_index:06d}.json'), model)
        expected_mask = torch.tensor([[bool(a and b and c) for a, b, c in zip(row['attention_mask'][:-1], row['attention_mask'][1:], row['loss_mask'][1:])]], device=device)
        if (cache.get('trace_id') != block['trace_id'] or cache.get('start') != 0 or cache.get('end') != block['end']
                or cache.get('coverage_hash') != block['coverage_hash'] or cache.get('domain') != row['domain']
                or cache['input_ids'].tolist() != [row['input_ids']] or cache['attention_mask'].tolist() != [row['attention_mask']]
                or cache['labels'].tolist() != [row['input_ids'][1:]] or not torch.equal(cache['mask'].bool(), expected_mask)):
            raise ValueError('teacher cache does not match full trace')
        optimizer.zero_grad(set_to_none=True)
        hidden = decoder_hidden(model, cache['input_ids'], cache['attention_mask'])
        loss = chunked_distillation_backward(model, hidden, cache, config.get('lm_head_token_chunk_size', 128), config.get('vocab_chunk_size', 4096))
        if not torch.isfinite(loss):
            raise ValueError('non-finite distillation loss')
        optimizer.step()
        scheduler.step()
        elapsed = elapsed_before_session + time.monotonic() - session_started
        valid_tokens = int(cache['mask'].sum().item())
        cumulative_tokens += valid_tokens
        fingerprints = fingerprints_for(index // steps_per_round)
        checkpoint = directory / f'checkpoint-{(index + 1) % 2}.pt'
        save_checkpoint(checkpoint, model, optimizer, scheduler, {'position': index + 1, 'context_policy': 'full_sequence', 'head_strategy': 'token_chunked_exact_v1', 'precision_strategy': 'head_native_probability_fp32', 'lm_head_token_chunk_size': config.get('lm_head_token_chunk_size', 128), 'parent_round': index // steps_per_round,
                        'parent_tokens': parent_tokens, 'parent_wall_sec': parent_wall_sec,
                        'cumulative_tokens': cumulative_tokens, 'wall_sec': elapsed,
                        'parent_resume_policy': 'optimizer_rng_with_new_schedule' if parent_path else None}, fingerprints)
        if (index + 1) % (len(caches) * epochs) == 0:
            snapshot = directory / f'round-{(index + 1) // (len(caches) * epochs):03d}.pt'
            partial = snapshot.with_name(snapshot.name + '.partial')
            shutil.copyfile(checkpoint, partial)
            if sha256_file(partial) != sha256_file(checkpoint):
                raise IOError('round snapshot hash mismatch')
            partial.replace(snapshot)
        curve = {'step': index + 1, 'domain': cache.get('domain'), 'valid_tokens': valid_tokens,
                 'cumulative_tokens': cumulative_tokens, 'loss': loss.item(), 'wall_sec': elapsed,
                 'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                 'parent_tokens': parent_tokens, 'parent_wall_sec': parent_wall_sec,
                 'parent_resume_policy': 'optimizer_rng_with_new_schedule' if parent_path else None}
        atomic_write_json(progress_path, {'checkpoint': checkpoint.name, 'sha256': sha256_file(checkpoint),
                          'position': index + 1, 'loss': loss.item(), 'cumulative_tokens': cumulative_tokens,
                          'wall_sec': elapsed, 'curve': curve, 'parent_tokens': parent_tokens, 'parent_wall_sec': parent_wall_sec,
                          'parent_resume_policy': 'optimizer_rng_with_new_schedule' if parent_path else None})
        commit_curve(curve)
    model.save_pretrained(directory)
    return sorted(p for p in directory.rglob('*') if p.is_file() and not p.name.endswith('.partial'))


def _check_compute(config):
    # 2026-11-12: 실제 모델 작업 전에 BF16 forward/backward가 유한한지 세션마다 직접 검증한다.
    import torch
    device = config.get('device', 'cuda')
    if device == 'cpu':
        if not config.get('fixture_mode', False):
            raise ValueError('CPU is supported only in explicit fixture mode')
        return {'fixture_mode': True, 'executed': False}
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        raise ValueError('a CUDA GPU with BF16 support is required')
    from .cuda_validation import runtime_smoke
    result = runtime_smoke(device, forward_only=config.get('distillation_method') == 'dust')
    return {'fixture_mode': False, 'executed': True, 'finite': True, 'details': result}


def _run_stage(stage, config, run_dir):
    from .sequence import token_slices
    token_slices(0, config.get('lm_head_token_chunk_size', 128))
    if any(key in config for key in ('max_new_tokens', 'sequence_length', 'processing_sequence_length')):
        raise ValueError('legacy sequence configuration is unsupported; use context_policy=full_sequence')
    if config.get('context_policy') != 'full_sequence':
        raise ValueError('context_policy must be full_sequence; use a new run')
    if config.get('generation_policy', 'model_max_context') != 'model_max_context':
        raise ValueError('generation_policy must be model_max_context')
    if stage not in STAGES:
        raise ValueError(f'unknown stage: {stage}')
    smoke = _check_compute(config) if stage not in ('data',) else None
    root = Path(run_dir).resolve()
    state = RunState(root, config)
    if state.is_complete(stage):
        if stage == 'data':
            _check_data_inputs(config, root)
        return 'complete'
    # 2026-11-13: Colab 로컬 원본이 사라지면 고정 입력에서 다시 만들고 기존 해시와 비교한다.
    if config.get('local_work_dir'):
        dependencies = {'prune': ('download',), 'traces': ('download', 'prune'),
                        'teacher-cache': ('download', 'prune'), 'quantize': ('download', 'prune'),
                        'evaluate': ('download', 'prune'), 'export': ('download', 'prune')}.get(stage, ())
        for dependency in dependencies:
            if not state.is_complete(dependency):
                _run_stage(dependency, config, root)
                state = RunState(root, config)
    if stage == 'data':
        outputs = _data_stage(config, root)
    elif stage == 'traces':
        outputs = _trace_stage(config, root, state)
    elif stage == 'teacher-cache':
        outputs = _teacher_cache_stage(config, root, state)
    elif stage == 'distill':
        outputs = _distill_stage(config, root, state)
    elif stage == 'evaluate':
        from .evaluation import evaluate_stage
        outputs = evaluate_stage(config, root, state)
    elif stage == 'export':
        from .distribution import export_stage
        outputs = export_stage(config, root, state)
    elif stage == 'verify':
        from .distribution import verify_stage
        outputs = verify_stage(config, root, state)
    elif stage == 'quantize':
        import torch
        from .modeling_putare import load_bf16
        from .quantization import quantize_model
        if not state.is_complete('traces'):
            raise ValueError('quantize requires completed traces')
        rows = json.loads((root / 'traces/calibration.json').read_text(encoding='utf-8'))
        from .sequence import full_sequence
        model = load_bf16(storage_path(root, config, 'prune'), device=config.get('device', 'cuda'))
        blocks = [full_sequence(row, row.get('trace_id', str(i)), model) for i, row in enumerate(rows)]
        batches = [{name: torch.tensor([block[name]], dtype=torch.long) for name in ('input_ids', 'attention_mask')} for block in blocks]
        directory = root / 'quantize'
        if config.get('local_work_dir'):
            spool_root = storage_path(root, config, 'activation-spool')
            spool_root.mkdir(parents=True, exist_ok=True)
            quantized, report = quantize_model(model, batches, directory, config.get('quantization', {}), spool_dir=spool_root)
        else:
            quantized, report = quantize_model(model, batches, directory, config.get('quantization', {}))
        if config.get('local_work_dir'):
            require_free_space(directory, tensor_payload_bytes(quantized.state_dict()) + 16 * 1024 * 1024, context='quantized model export')
        quantized.save_pretrained(directory)
        atomic_write_json(directory / 'calibration-blocks.json', [{key: block[key] for key in ('trace_id', 'start', 'end', 'coverage_hash')} for block in blocks])
        atomic_write_json(directory / 'quantization-report.json', report)
        outputs = sorted(p for p in directory.rglob('*') if p.is_file())
    elif stage == 'prune':
        from .pruning import prune_checkpoint
        if not state.is_complete('download'):
            raise ValueError('prune requires completed download')
        directory = storage_path(root, config, 'prune')
        if config.get('local_work_dir') and 'prune' in state.state['stages'] and directory.exists():
            import uuid
            directory.rename(directory.with_name('prune-incomplete-' + uuid.uuid4().hex))
        prune_checkpoint(storage_path(root, config, 'download'), directory, config['mapping_path'])
        outputs = sorted(p for p in directory.rglob('*') if p.is_file())
        if not outputs:
            raise ValueError('prune produced no files')
    elif stage == 'download':
        import re
        from huggingface_hub import snapshot_download
        revision = config['base_revision']
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('base_revision must be a commit SHA')
        directory = storage_path(root, config, 'download')
        # 2026-11-12: 인증 없이 고정 revision의 모델 자산만 받고 실행 코드는 가져오지 않는다.
        fixture = config.get('fixture_source_dir')
        if fixture:
            import shutil
            if not config.get('fixture_mode') or config.get('device') != 'cpu':
                raise ValueError('local fixture source requires CPU fixture mode')
            directory.mkdir(parents=True, exist_ok=True)
            for path in Path(fixture).iterdir():
                if path.is_file() and (path.suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja', '.tiktoken') or path.name in ('README.md', 'LICENSE', 'NOTICE')):
                    partial = directory / (path.name + '.partial')
                    shutil.copyfile(path, partial)
                    if sha256_file(path) != sha256_file(partial):
                        raise IOError('fixture copy hash mismatch')
                    partial.replace(directory / path.name)
        else:
            snapshot_download(repo_id=config['base_repo'], revision=revision, token=False, local_dir=str(directory),
                              cache_dir=str(storage_path(root, config, 'cache') / 'hub'),
                              allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken', '*.jinja', 'README.md', 'LICENSE*', 'NOTICE*'])
        outputs = sorted(p for p in directory.rglob('*') if p.is_file() and '.cache' not in p.relative_to(directory).parts)
        if not (directory / 'config.json').is_file() or not any(p.suffix == '.safetensors' for p in outputs):
            raise ValueError('download missing model config or safetensors weights')
    elif stage == 'preflight':
        import importlib.metadata
        import shutil
        import subprocess
        import torch
        import transformers
        free = shutil.disk_usage(root).free
        cache_path = storage_path(root, config, 'cache')
        cache_path.mkdir(parents=True, exist_ok=True)
        cache_free = shutil.disk_usage(cache_path).free
        if config.get('local_work_dir'):
            budgets = config.get('storage_budgets')
            if not isinstance(budgets, dict) or set(budgets) != {'local_preflight_bytes', 'durable_preflight_bytes'}:
                raise ValueError('split storage requires local and durable preflight budgets')
            require_free_space(cache_path, budgets['local_preflight_bytes'], context='preflight local')
            require_free_space(root, budgets['durable_preflight_bytes'], context='preflight durable')
        elif min(free, cache_free) < config.get('min_disk_free_bytes', 0):
            raise ValueError('insufficient free disk space')
        gpu = None
        driver = None
        if str(config.get('device', 'cuda')).startswith('cuda') and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(config.get('device', 'cuda'))
            gpu = {'name': props.name, 'vram_bytes': props.total_memory,
                   'compute_capability': [props.major, props.minor]}
            try:
                query = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                       capture_output=True, text=True, timeout=10, check=True)
                driver = query.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                driver = None
        dependencies = sorted(f'{dist.metadata["Name"]}=={dist.version}' for dist in importlib.metadata.distributions() if dist.metadata.get('Name'))
        package = Path(__file__).resolve().parent
        lock = package.parent / 'requirements-linux-cu130.txt'
        report = root / 'preflight.json'
        atomic_write_json(report, {'python': platform.python_version(), 'torch': torch.__version__,
            'transformers': transformers.__version__, 'torch_cuda': torch.version.cuda,
            'cuda_available': torch.cuda.is_available(), 'gpu': gpu, 'driver': driver,
            'bf16_smoke': smoke, 'disk': {'run_free_bytes': free, 'cache_free_bytes': cache_free,
                                        'budgets': config.get('storage_budgets')},
            'dependencies': dependencies, 'lock_sha256': sha256_file(lock) if lock.is_file() else None,
            'code_sha256': {p.name: sha256_file(p) for p in sorted(package.glob('*.py'))}})
        outputs = [report]
    else:
        raise AssertionError(f'unhandled stage: {stage}')
    state.complete(stage, outputs)
    return 'complete'


def run_stage(stage, config, run_dir):
    # 2026-11-12: 예외 메시지에 민감한 경로가 포함될 수 있어 유형만 기록한다.
    import datetime
    import os
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    fingerprint, _ = run_identity(config)
    def journal(status, error_type=None, storage_error=None):
        item = {'time': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'stage': stage,
                'status': status, 'fingerprint': fingerprint}
        if error_type:
            item['error_type'] = error_type
        if storage_error is not None:
            item['storage_failure'] = {'context': storage_error.context, 'required_bytes': storage_error.required_bytes,
                                       'available_bytes': storage_error.available_bytes}
        with (root / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    from .progress import Progress, use_progress
    progress = Progress(stage, root)
    journal('started')
    progress.emit('stage_started', force=True, completed_tasks=0, total_tasks=1)
    try:
        with use_progress(progress):
            result = _run_stage(stage, config, root)
    except BaseException as exc:
        journal('interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed', type(exc).__name__,
                exc if isinstance(exc, StorageSpaceError) else None)
        progress.emit('stage_interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'stage_failed', force=True, error_type=type(exc).__name__)
        raise
    journal('completed')
    progress.context = {}
    progress.emit('stage_finished', force=True, completed_tasks=1, total_tasks=1)
    return result
