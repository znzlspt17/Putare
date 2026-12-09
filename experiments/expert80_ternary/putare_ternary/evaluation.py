"""Fixed-answer, teacher-forced evaluation."""
import json
import math
from pathlib import Path
import torch
from transformers import AutoTokenizer
from .artifacts import atomic_write_json, sha256_file
from .metrics import full_vocabulary_metrics
from .sequence import full_sequence, decoder_hidden, head_logits, token_slices
from .modeling_putare import PutareForCausalLM, load_bf16


def evaluation_prefix(tokenizer, prompt, config):
    if not tokenizer.chat_template:
        if config.get('teacher_generation', {}).get('enable_thinking'):
            raise ValueError('thinking evaluation requires a chat template')
        return prompt
    thinking = config.get('teacher_generation', {}).get('enable_thinking', False)
    options = {'enable_thinking': True} if thinking else {}
    prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                           add_generation_prompt=True, **options)
    # 2026-11-13: 고정 정답을 thought가 아니라 final 답변 위치에서 평가한다.
    # 생성된 thinking trajectory의 품질을 측정하는 지표는 아니다.
    return prefix + '<|channel>thought\n<channel|>' if thinking else prefix


def _compare(teacher, student, tokenizer, rows, config):
    # 2026-11-12: 교사의 동일한 라우팅 입력으로 비교하여 전문가 양자화 오차를 분리한다.
    sums, current, hooks, block_records = {}, {}, [], {}
    def capture(index):
        def hook(_module, args, reference):
            actual = student.base.model.layers[index].experts(*args)
            if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
                raise ValueError('non-finite expert output')
            pair = current.setdefault(str(index), [0., 0.])
            pair[0] += (reference.float() - actual.float()).square().sum().item()
            pair[1] += reference.float().square().sum().item()
        return hook
    if len(teacher.model.layers) != len(student.base.model.layers):
        raise ValueError('layer count mismatch')
    for i, layer in enumerate(teacher.model.layers):
        hooks.append(layer.experts.register_forward_hook(capture(i)))
    try:
        with torch.no_grad():
            for row_number, row in enumerate(rows):
                domain = row['domain']
                from .progress import report
                report('task_progress', domain=domain, item=row_number + 1, total=len(rows))
                if domain not in ('math', 'code'):
                    raise ValueError('invalid evaluation domain')
                templated = bool(tokenizer.chat_template)
                prompt = evaluation_prefix(tokenizer, row['prompt'], config)
                prefix = tokenizer(prompt, add_special_tokens=not templated)['input_ids']
                answer = tokenizer(row['answer'], add_special_tokens=False)['input_ids']
                if not prefix or not answer:
                    raise ValueError('empty prompt or answer tokens')
                row_tokens = {'input_ids': prefix + answer, 'attention_mask': [1] * (len(prefix) + len(answer)),
                              'loss_mask': [0] * len(prefix) + [1] * len(answer)}
                # 2026-11-12: 교사와 학생 모두 정답의 앞부분과 전체 prompt를 참조한다.
                full_sequence(row_tokens, row.get('id', f'evaluation-{row_number:06d}'), student)
                for block in [full_sequence(row_tokens, row.get('id', f'evaluation-{row_number:06d}'), teacher)]:
                    block_records.setdefault(domain, []).append({key: block[key] for key in ('trace_id', 'start', 'end', 'coverage_hash')})
                    if not any(block['loss_mask'][1:]):
                        continue
                    device = next(teacher.parameters()).device
                    ids = torch.tensor([block['input_ids']], device=device)
                    mask = torch.tensor([block['loss_mask'][1:]], device=device)
                    current.clear()
                    teacher_hidden = decoder_hidden(teacher, ids)
                    student_hidden = decoder_hidden(student, ids)
                    totals = {}
                    for part in token_slices(mask.shape[1], config.get('lm_head_token_chunk_size', 128)):
                        if not mask[:, part].bool().any():
                            continue
                        a = head_logits(teacher, teacher_hidden[:, part])
                        b = head_logits(student, student_hidden[:, part])
                        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                            raise ValueError('non-finite logits')
                        chunk = full_vocabulary_metrics(a, b, ids[:, 1:][:, part], mask[:, part], config.get('vocab_chunk_size', 4096))
                        n = chunk['tokens']
                        report('task_progress', domain=domain, item=row_number + 1, total=len(rows), tokens=totals.get('tokens', 0) + n)
                        totals['tokens'] = totals.get('tokens', 0) + n
                        for key, value in chunk.items():
                            if key != 'tokens': totals[key] = totals.get(key, 0.) + value * n
                        del a, b
                    metrics = {key: value if key == 'tokens' else value / totals['tokens'] for key, value in totals.items()}
                    if not all(math.isfinite(v) for v in metrics.values()):
                        raise ValueError('non-finite evaluation metric')
                    result = sums.setdefault(domain, {'tokens':0,'error':0.,'energy':0.,'layers':{}})
                    n = metrics['tokens']; result['tokens'] += n
                    for layer, pair in current.items():
                        layer_sum = result['layers'].setdefault(layer, [0., 0.])
                        layer_sum[0] += pair[0]; layer_sum[1] += pair[1]
                        result['error'] += pair[0]; result['energy'] += pair[1]
                    for key, value in metrics.items():
                        if key != 'tokens': result[key] = result.get(key, 0.) + value * n
    finally:
        for hook in hooks: hook.remove()
    for result in sums.values():
        error, energy = result.pop('error'), result.pop('energy')
        layers = result.pop('layers')
        if not energy: raise ValueError('reference expert output has zero energy')
        for key in result:
            if key != 'tokens': result[key] /= result['tokens']
        result['expert_nmse'] = error / energy
        result['expert_nmse_by_layer'] = {k: v[0] / v[1] if v[1] else None for k,v in layers.items()}
    for domain, result in sums.items():
        result['blocks'] = block_records[domain]
    return sums


def evaluate_stage(config, root, state, include_distill=None):
    root = Path(root)
    for dep in ('data','prune','quantize'):
        if not state.is_complete(dep): raise ValueError(f'evaluate requires completed {dep}')
    if include_distill is None: include_distill = False
    if include_distill and not state.is_complete('distill'): raise ValueError('distill is incomplete')
    device = config.get('device','cuda')
    from .artifacts import storage_path
    teacher = load_bf16(storage_path(root, config, 'prune'), device=device)
    teacher.config._experts_implementation = 'eager'
    tokenizer = AutoTokenizer.from_pretrained(storage_path(root, config, 'download'), local_files_only=True, token=False)
    splits = ('dev','final') if include_distill else ('dev',)
    datasets = {s:json.loads((root/'data'/f'{s}.json').read_text(encoding='utf-8')) for s in splits}
    selection = None
    if include_distill:
        selection = {'selected_model':'distill', 'rule':'final saved distill model fixed before final evaluation',
                     'files':{p.name:sha256_file(p) for p in sorted((root/'distill').glob('*.safetensors'))}}
        selection['files']['config.json'] = sha256_file(root/'distill/config.json')
        if len(selection['files']) < 2: raise ValueError('selected distill weights are missing')
        selection_path = root/'export-evaluation/selection.json'
        if selection_path.exists() and json.loads(selection_path.read_text(encoding='utf-8')) != selection:
            raise ValueError('final selection changed; use a new run')
        atomic_write_json(selection_path, selection)
    models = [('quantize', root/'quantize', None)]
    if include_distill:
        models.append(('distill', root/'distill', None))
        models.extend((p.stem, root/'quantize', p) for p in sorted((root/'distill').glob('round-*.pt')))
    results = {}
    for name, source, checkpoint in models:
        model = PutareForCausalLM.from_pretrained(source, local_files_only=True).to(device).eval()
        if checkpoint:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)['scales']
            params = dict(model.named_parameters())
            if set(saved) != {n for n,p in params.items() if p.requires_grad}: raise ValueError('checkpoint scales mismatch')
            with torch.no_grad():
                for n,v in saved.items(): params[n].copy_(v)
        results[name] = {s:_compare(teacher, model, tokenizer, rows, config)
                         for s,rows in datasets.items() if s == 'dev' or name in ('quantize', 'distill')}
        del model
    path = root / ('export-evaluation' if include_distill else 'evaluate') / 'metrics.json'
    report = {'method':'teacher_forced_reference_answer_full_vocabulary', 'processing': {'strategy': 'full_sequence', 'head_strategy': 'token_chunked_exact_v1', 'lm_head_token_chunk_size': config.get('lm_head_token_chunk_size', 128), 'precision_strategy': 'head_native_probability_fp32', 'answer_prefix': 'thinking_on_empty_thought_fixed_answer' if config.get('teacher_generation', {}).get('enable_thinking') else 'legacy_default_chat_template', 'thinking_trajectory_evaluated': False}, 'selection':selection, 'models':results}
    json.dumps(report, allow_nan=False)
    atomic_write_json(path, report)
    return [path, selection_path] if include_distill else [path]
