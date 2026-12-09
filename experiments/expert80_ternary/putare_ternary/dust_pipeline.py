"""Stage integration for forward-only OpenBonsai scale distillation with Dust."""
import hashlib
import json
import os
import random
import time
from pathlib import Path
import torch
from .artifacts import atomic_torch_save, atomic_write_json, sha256_file, require_free_space, tensor_payload_bytes
from .dust import dust_optimizer, dust_step
from .modeling_putare import PutareForCausalLM
from .sequence import full_sequence
from .training import gptq_fingerprint


def execution_options():
    """실험 recipe와 분리한 공개 실행 옵션만 읽는다."""
    try:
        physical=int(os.environ.get('PUTARE_DUST_PHYSICAL_BATCH_SIZE','2'))
    except ValueError:
        raise ValueError('invalid physical draw execution batch') from None
    cache=os.environ.get('PUTARE_DUST_WEIGHT_CACHE','0')
    if physical<=0 or cache not in ('0','1'):
        raise ValueError('invalid physical execution batch or weight cache flag')
    return {'physical_draw_batch_size':physical,'weight_cache':cache=='1'}


def dust_distill_stage(config, root, state):
    # 2026-11-13: 재개 시 원본 GPTQ, 교사 cache, recipe 및 backend 식별을 엄격히 고정한다.
    for dependency in ('quantize', 'teacher-cache'):
        if not state.is_complete(dependency):
            raise ValueError(f'distill requires completed {dependency}')
    if config.get('microbatch_size', 1) != 1:
        raise ValueError('Dust currently requires microbatch_size=1')
    recipe = config.get('dust_recipe')
    execution=execution_options()
    if execution['physical_draw_batch_size'] % recipe['nrep']:
        raise ValueError('physical draw batch must contain complete logical nrep groups')
    recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    cache_dir = root / 'teacher-cache'
    cache_progress = json.loads((cache_dir / 'progress.json').read_text(encoding='utf-8'))
    traces = json.loads((root / 'traces/train.json').read_text(encoding='utf-8'))
    expected = {f'train-{i:06d}-000000.pt' for i, row in enumerate(traces) if any(row['loss_mask'][1:])}
    if not expected or set(cache_progress) != expected or {p.name for p in cache_dir.glob('train-*.pt')} != expected:
        raise ValueError('teacher cache set does not match full traces')
    caches = [cache_dir / name for name in sorted(expected)]
    if any(sha256_file(path) != cache_progress[path.name] for path in caches):
        raise ValueError('teacher cache hash mismatch')
    random.seed(int(config.get('seed', 42)))
    torch.manual_seed(int(config.get('seed', 42)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.get('seed', 42)))
    model = PutareForCausalLM.from_pretrained(root / 'quantize', local_files_only=True).to(config.get('device', 'cuda')).eval()
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    optimizer, _ = dust_optimizer(model, recipe)
    parameters = {name: parameter for name, parameter in model.named_parameters() if name.endswith('.log_mult')}
    if not parameters:
        raise ValueError('model has no expert scales')
    gptq = gptq_fingerprint(root / 'quantize')
    directory = root / 'distill'
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / 'progress.json'
    curve_path = directory / 'curve.jsonl'
    def commit_curve(curve):
        if curve_path.exists():
            with curve_path.open(encoding='utf-8') as stream:
                for line in stream:
                    previous = json.loads(line)
                    if previous['step'] == curve['step']:
                        if previous != curve:
                            raise ValueError('curve checkpoint mismatch')
                        return
        import os
        with curve_path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(curve) + '\n')
            output.flush()
            os.fsync(output.fileno())
    total = len(caches) * int(config.get('epochs', 1)) * int(config.get('rounds', 1))
    if total <= 0:
        raise ValueError('epochs and rounds must be positive')
    position, cumulative_tokens, elapsed, forwards = 0, 0, 0., 0
    processed_tokens, evaluated_loss_tokens, unique_tokens, seen_cache = 0, 0, 0, set()
    parent_lineage = None
    parent_path = config.get('parent_checkpoint')
    identity = {'gptq': gptq, 'recipe': recipe_hash, 'method': 'dust_openbonsai_v1'}
    checkpoint_path = None
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding='utf-8'))
        checkpoint_path = directory / progress['checkpoint']
        if sha256_file(checkpoint_path) != progress['sha256']:
            raise ValueError('checkpoint hash mismatch')
    elif parent_path:
        checkpoint_path = Path(parent_path)
    if checkpoint_path:
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if saved.get('identity') != identity or set(saved['scales']) != set(parameters):
            raise ValueError('Dust checkpoint method, recipe or model mismatch')
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(saved['scales'][name])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        random.setstate(saved['python_rng'])
        if saved['cuda_rng']:
            if not torch.cuda.is_available() or len(saved['cuda_rng']) != torch.cuda.device_count():
                raise ValueError('checkpoint CUDA device count differs')
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if progress_path.exists():
            position = saved['position']
            cumulative_tokens = saved['cumulative_tokens']
            elapsed = saved['wall_sec']
            forwards = saved['forward_count']
            processed_tokens = saved['processed_tokens']
            evaluated_loss_tokens = saved['evaluated_loss_tokens']
            unique_tokens = saved['unique_training_tokens']
            seen_cache = set(saved['seen_cache'])
            if position != progress['position'] or not 0 <= position <= total:
                raise ValueError('checkpoint position mismatch')
            parent_lineage = saved.get('parent_lineage')
            commit_curve(progress['curve'])
        else:
            parent_lineage = {'sha256': sha256_file(checkpoint_path), 'cumulative_tokens': saved['cumulative_tokens'],
                              'wall_sec': saved['wall_sec'], 'forward_count': saved['forward_count']}
    device = next(model.parameters()).device
    start = time.monotonic()
    prior_elapsed = elapsed
    from .progress import report
    report('execution_profile',force=True,**execution,logical_nrep=recipe['nrep'],resume_position=position)
    profile={**execution,'logical_nrep':recipe['nrep'],'resume_position':position,
             'method':'dust_openbonsai_v1'}
    profile_hash=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()[:16]
    atomic_write_json(directory / f'execution-profile-{position:06d}-{profile_hash}.json',profile)
    for index in range(position, total):
        report('task_progress', update=index + 1, updates=total)
        path = caches[index % len(caches)]
        cache = torch.load(path, map_location=device, weights_only=True)
        row_index = int(path.name.split('-')[1])
        row = traces[row_index]
        block = full_sequence(row, row.get('trace_id', f'train-{row_index:06d}.json'), model)
        mask = torch.tensor([[bool(a and b and c) for a, b, c in zip(row['attention_mask'][:-1], row['attention_mask'][1:], row['loss_mask'][1:])]], device=device)
        if (cache.get('teacher_format') != 'openbonsai_fp16_logp_v1' or cache.get('log_probabilities', torch.empty(0)).dtype != torch.float16
                or cache.get('context_policy') != 'full_sequence' or cache.get('head_strategy') != 'token_chunked_exact_v1'
                or cache.get('trace_id') != block['trace_id'] or cache.get('start') != 0 or cache.get('end') != block['end']
                or cache.get('coverage_hash') != block['coverage_hash'] or cache.get('domain') != row['domain']
                or cache['input_ids'].tolist() != [row['input_ids']] or cache['attention_mask'].tolist() != [row['attention_mask']]
                or cache['labels'].tolist() != [row['input_ids'][1:]] or not torch.equal(cache['mask'].bool(), mask)):
            raise ValueError('teacher cache does not match full trace and Dust format')
        kwargs=execution if execution!={'physical_draw_batch_size':2,'weight_cache':False} else {}
        result = dust_step(model, cache, recipe, config.get('lm_head_token_chunk_size', 128),**kwargs)
        cumulative_tokens += result['valid_tokens']
        forwards += result['forward_count']
        processed_tokens += len(row['input_ids']) * result['forward_count']
        evaluated_loss_tokens += result['valid_tokens'] * result['forward_count']
        if path.name not in seen_cache:
            unique_tokens += result['valid_tokens']
            seen_cache.add(path.name)
        elapsed = prior_elapsed + time.monotonic() - start
        checkpoint = directory / f'checkpoint-{(index + 1) % 2}.pt'
        snapshot = {'identity': identity, 'scales': {n: p.detach().cpu().clone() for n, p in parameters.items()},
                    'optimizer': optimizer.state_dict(), 'position': index + 1, 'cumulative_tokens': cumulative_tokens,
                    'wall_sec': elapsed, 'forward_count': forwards, 'parent_lineage': parent_lineage, 'torch_rng': torch.get_rng_state(),
                    'processed_tokens': processed_tokens, 'evaluated_loss_tokens': evaluated_loss_tokens,
                    'unique_training_tokens': unique_tokens, 'seen_cache': sorted(seen_cache),
                    'python_rng': random.getstate(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    'execution':execution}
        atomic_torch_save(checkpoint, snapshot)
        steps_per_round = len(caches) * int(config.get('epochs', 1))
        if (index + 1) % steps_per_round == 0:
            round_path = directory / f'round-{(index + 1) // steps_per_round:03d}.pt'
            atomic_torch_save(round_path, snapshot)
        curve = {'step': index + 1, 'domain': row['domain'], 'loss': result['loss'],
                 'valid_tokens': result['valid_tokens'], 'cumulative_tokens': cumulative_tokens,
                 'forward_count': forwards, 'processed_tokens': processed_tokens,
                 'evaluated_loss_tokens': evaluated_loss_tokens, 'unique_training_tokens': unique_tokens,
                 'wall_sec': elapsed, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                 'peak_cpu_cache_bytes': result['peak_cpu_cache_bytes'], 'parent_lineage': parent_lineage,
                 'recipe_sha256': recipe_hash, 'method': 'dust_openbonsai_v1'}
        # 2026-11-14: 평가한 시퀀스 수와 batched decoder 호출 수를 구분한다.
        # 이전 checkpoint의 누적 계측을 소급해 새 실행 방식으로 해석하지 않는다.
        curve.update(update_forward_count=result['forward_count'],
                     update_decoder_calls=result.get('decoder_calls'),
                     activation_spool_bytes=result.get('activation_spool_bytes'),
                     routed_projection_count=result.get('routed_projection_count'),
                     physical_draw_batch_size=execution['physical_draw_batch_size'],
                     weight_cache=execution['weight_cache'],
                     weight_cache_bytes=result.get('peak_cached_bytes'),
                     cached_codes_bytes=result.get('peak_codes_bytes'),
                     cached_weight_bytes=result.get('peak_weight_bytes'),
                     weight_cache_max_bytes=result.get('weight_cache_max_bytes'),
                     weight_cache_budget_misses=result.get('weight_cache_budget_misses'),
                     execution='gpu_cache_physical_pairs_v3')
        atomic_write_json(progress_path, {'checkpoint': checkpoint.name, 'sha256': sha256_file(checkpoint),
                                          'position': index + 1, 'curve': curve})
        commit_curve(curve)
    require_free_space(directory, tensor_payload_bytes(model.state_dict()) + 16 * 1024 * 1024, context='distilled model export')
    model.save_pretrained(directory)
    return sorted(p for p in directory.rglob('*') if p.is_file() and not p.name.endswith('.partial'))
