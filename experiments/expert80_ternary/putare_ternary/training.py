"""Scale-only distillation primitives."""
import torch
import torch.nn.functional as F


def topk_tail_cross_entropy(logits, indices, probabilities, mask, vocab_chunk_size=4096):
    # 2026-11-12: 잔여 확률을 별도 bucket으로 계산하고 어휘 chunk로 메모리를 제한한다.
    if logits.shape[:-1] != indices.shape[:-1] or indices.shape != probabilities.shape or mask.shape != logits.shape[:-1]:
        raise ValueError('incompatible cache and logits')
    if not mask.bool().any() or vocab_chunk_size <= 0:
        raise ValueError('no valid tokens or invalid chunk size')
    vocab = logits.shape[-1]
    indices = indices.long()
    sorted_indices = indices.sort(-1).values
    if ((indices < 0) | (indices >= vocab)).any() or (sorted_indices[..., 1:] == sorted_indices[..., :-1]).any():
        raise ValueError('invalid or duplicate top-k indices')
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities.sum(-1) > 1.00001).any():
        raise ValueError('invalid teacher probabilities')
    tail = (1 - probabilities.sum(-1)).clamp_min(0)
    if indices.shape[-1] == vocab and (tail > 1e-6).any():
        raise ValueError('nonzero tail with full vocabulary')
    denominator = None
    tail_lse = torch.zeros(logits.shape[:-1], device=logits.device, dtype=torch.float32)
    found = torch.zeros_like(tail_lse, dtype=torch.bool)
    for start in range(0, vocab, vocab_chunk_size):
        stop = min(start + vocab_chunk_size, vocab)
        chunk = logits[..., start:stop].float()
        part = torch.logsumexp(chunk, -1)
        denominator = part if denominator is None else torch.logaddexp(denominator, part)
        # sentinel 열에 범위 밖 인덱스를 scatter해 다른 chunk의 토큰을 가리지 않는다.
        width = stop - start
        local = torch.where((indices >= start) & (indices < stop), indices - start, width)
        extended = torch.cat((chunk, torch.zeros_like(chunk[..., :1])), -1)
        excluded = torch.zeros_like(extended, dtype=torch.bool).scatter(-1, local, True)[..., :width]
        has_tail = (~excluded).any(-1)
        masked = chunk.masked_fill(excluded, -torch.inf)
        masked = torch.where(has_tail[..., None], masked, torch.zeros_like(masked))
        part_tail = torch.logsumexp(masked, -1)
        merged = torch.where(found, torch.logaddexp(tail_lse, part_tail), part_tail)
        tail_lse = torch.where(has_tail, merged, tail_lse)
        found = found | has_tail
    selected = logits.gather(-1, indices).float()
    top_loss = -(probabilities * (selected - denominator[..., None])).sum(-1)
    tail_loss = torch.where(found, tail * (denominator - tail_lse), torch.zeros_like(tail))
    return (top_loss + tail_loss)[mask.bool()].mean()


def aligned_teacher_cache(logits, input_ids, attention_mask, loss_mask, k=64):
    # 2026-11-12: 위치 t의 teacher 분포는 t+1 정답과 짝지어 padding과 제외 토큰을 건너뛴다.
    if logits.shape[:-1] != input_ids.shape or input_ids.shape != attention_mask.shape or input_ids.shape != loss_mask.shape:
        raise ValueError('incompatible teacher inputs')
    if logits.shape[-2] < 2 or not 1 <= k <= logits.shape[-1]:
        raise ValueError('invalid sequence length or top-k')
    probabilities, indices = logits[..., :-1, :].float().softmax(-1).topk(k, dim=-1)
    mask = attention_mask[..., :-1].bool() & attention_mask[..., 1:].bool() & loss_mask[..., 1:].bool()
    return {'indices': indices, 'probabilities': probabilities, 'labels': input_ids[..., 1:], 'mask': mask}


def configure_scale_training(model, learning_rate):
    # 2026-11-12: 코드와 나머지 가중치를 고정해 ternary scale만 학습한다.
    scales = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.rsplit('.', 1)[-1] == 'log_mult')
        if parameter.requires_grad:
            scales.append(parameter)
    if not scales:
        raise ValueError('model has no trainable ternary scales')
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()
    return torch.optim.AdamW(scales, lr=learning_rate, weight_decay=0.0)


def save_checkpoint(path, model, optimizer, scheduler, progress, fingerprints):
    # 2026-11-12: optimizer, scheduler, RNG와 위치를 함께 기록해야 중단 후 동일한 순서로 재개된다.
    import os
    import random
    from pathlib import Path
    from .artifacts import sha256_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    if set(fingerprints) != {'gptq', 'parent'} or not all(fingerprints.values()):
        raise ValueError('GPTQ and parent fingerprints are required')
    state = {'fingerprints': fingerprints, 'scales': {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad},
             'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'progress': progress,
             'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate(),
             'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    with partial.open('wb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    digest = sha256_file(partial)
    os.replace(partial, path)
    if sha256_file(path) != digest:
        raise IOError('checkpoint verification failed')


def load_checkpoint(path, model, optimizer, scheduler, fingerprints):
    import random
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['fingerprints'] != fingerprints:
        raise ValueError('checkpoint fingerprint mismatch; use a new run')
    parameters = dict(model.named_parameters())
    expected = {name for name, p in parameters.items() if p.requires_grad}
    if set(state['scales']) != expected:
        raise ValueError('checkpoint scale parameters do not match model')
    with torch.no_grad():
        for name, value in state['scales'].items():
            parameters[name].copy_(value)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['torch_rng'])
    random.setstate(state['python_rng'])
    if state['cuda_rng']:
        if not torch.cuda.is_available() or torch.cuda.device_count() != len(state['cuda_rng']):
            raise ValueError('checkpoint CUDA device count differs')
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['progress']


@torch.no_grad()
def generate_trace(model, tokenizer, prompt, generation=None, item_seed=None):
    # 2026-11-12: 실제 모델 한도에서 chat template 적용 입력을 뺀 예산을 사용한다.
    templated = bool(getattr(tokenizer, 'chat_template', None))
    if templated:
        template_options = {'enable_thinking': generation['enable_thinking']} if generation is not None else {}
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True, **template_options)
        if generation is not None and generation['enable_thinking'] and '<|think|>' not in prompt:
            raise ValueError('chat template did not enable thinking')
    elif generation is not None and generation['enable_thinking']:
        raise ValueError('thinking generation requires a chat template')
    kwargs = {'return_tensors': 'pt'}
    if templated:
        kwargs['add_special_tokens'] = False
    inputs = {name: value.to(model.device) for name, value in tokenizer(prompt, **kwargs).items()}
    prompt_length = inputs['input_ids'].shape[-1]
    text_config = getattr(model.config, 'text_config', model.config)
    maximum = text_config.max_position_embeddings
    budget = maximum - prompt_length
    if budget <= 0:
        raise ValueError('prompt reaches or exceeds model maximum context')
    from .progress import current_progress
    progress = current_progress()
    generation_options = {}
    if progress is not None:
        from transformers import StoppingCriteria, StoppingCriteriaList
        import time
        started = time.monotonic()
        class ObserveTokens(StoppingCriteria):
            # 2026-11-13: 중단 결정을 바꾸지 않고 실제 생성 길이만 관찰한다.
            def __call__(self, input_ids, scores, **kwargs):
                generated = max(0, input_ids.shape[-1] - prompt_length)
                elapsed = time.monotonic() - started
                progress.emit('token_progress', prompt_tokens=prompt_length, generated_tokens=generated,
                              generation_budget=budget, last_token_time=time.time(), tokens_per_second=generated / elapsed if elapsed > 0 else None)
                return False
        generation_options['stopping_criteria'] = StoppingCriteriaList([ObserveTokens()])
    if generation is None:
        result = model.generate(**inputs, max_new_tokens=budget, do_sample=False, **generation_options)
    else:
        if item_seed is None:
            raise ValueError('sampled generation requires an item seed')
        # 2026-11-13: 문항별 난수 상태를 독립적으로 고정해 중단 후 재개 순서의 영향을 없앤다.
        device = torch.device(model.device)
        devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(item_seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(item_seed)
            options = {key: generation[key] for key in ('do_sample', 'temperature', 'top_p', 'top_k')}
            result = model.generate(**inputs, max_new_tokens=budget, **options, **generation_options)
    tokens = result[0].tolist()
    generated = len(tokens) - prompt_length
    if generated <= 0:
        raise ValueError('teacher produced no answer tokens')
    eos = getattr(getattr(model, 'generation_config', None), 'eos_token_id', None)
    if eos is None:
        eos = getattr(tokenizer, 'eos_token_id', None)
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    reached = bool(eos_ids and tokens[-1] in eos_ids)
    return {'input_ids': tokens, 'attention_mask': inputs.get('attention_mask', torch.ones_like(inputs['input_ids']))[0].tolist() + [1] * generated,
            'loss_mask': [0] * prompt_length + [1] * generated,
            'prompt_tokens': prompt_length, 'generated_tokens': generated,
            'model_context_length': maximum, 'generation_budget': budget,
            'eos_reached': reached, 'stop_reason': 'eos' if reached else ('context_cap' if generated >= budget else 'other'),
            'hit_max_new_tokens': generated >= budget}


def gptq_fingerprint(directory):
    # 2026-11-12: 실행별 report와 임시 파일을 제외해 동일한 GPTQ 가중치를 다른 run에서도 식별한다.
    import hashlib
    import json
    from pathlib import Path
    from .artifacts import sha256_file
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if key not in ('_name_or_path', 'name_or_path')}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    # 2026-11-12: HF 인덱스가 가리키는 가중치만 사용해 UUID가 붙은 중간 layer 파일을 제외한다.
    index = directory / 'model.safetensors.index.json'
    weight_map = None
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding='utf-8')).get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError('invalid GPTQ model weight index')
        names = set(weight_map.values())
        if any(not isinstance(name, str) or Path(name).name != name or not name.endswith('.safetensors') for name in names):
            raise ValueError('invalid GPTQ model shard path')
        files = [directory / name for name in sorted(names)]
    else:
        files = [directory / 'model.safetensors']
    if any(not p.is_file() for p in files):
        raise ValueError('GPTQ model is missing indexed safetensors weights')
    identity = {'config': clean(config), 'weight_map': weight_map,
                'weights': {p.name: sha256_file(p) for p in files}}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def chunked_teacher_cache(model, hidden, input_ids, attention_mask, loss_mask, k, token_chunk_size):
    from .sequence import head_logits, token_slices
    if hidden.shape[:-1] != input_ids.shape or input_ids.shape != attention_mask.shape or input_ids.shape != loss_mask.shape or input_ids.shape[-1] < 2:
        raise ValueError('incompatible teacher inputs')
    indices, probabilities = [], []
    with torch.no_grad():
        for part in token_slices(input_ids.shape[-1] - 1, token_chunk_size):
            logits = head_logits(model, hidden[:, part])
            if not torch.isfinite(logits).all() or not 1 <= k <= logits.shape[-1]:
                raise ValueError('non-finite logits or invalid top-k')
            p, i = logits.float().softmax(-1).topk(k, dim=-1)
            probabilities.append(p.cpu())
            indices.append(i.cpu())
            from .progress import report
            report('task_progress', processed_tokens=part.stop, total_tokens=input_ids.shape[-1] - 1)
    mask = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool() & loss_mask[:, 1:].bool()
    return {'indices': torch.cat(indices, 1), 'probabilities': torch.cat(probabilities, 1),
            'labels': input_ids[:, 1:].cpu(), 'mask': mask.cpu()}


def chunked_distillation_backward(model, hidden, cache, token_chunk_size, vocab_chunk_size=4096):
    from .sequence import _causal_model, head_logits, token_slices
    if any(p.requires_grad for p in _causal_model(model).lm_head.parameters()):
        raise ValueError('chunked distillation requires a frozen LM head')
    mask = cache['mask'].bool()
    count = int(mask.sum().item())
    if not count or hidden.shape[1] != mask.shape[1] + 1:
        raise ValueError('invalid or empty distillation mask')
    # 2026-11-12: 각 head 조각의 dL/dh를 즉시 계산해 합친 뒤 원래 decoder 그래프에 한 번 역전파한다.
    # 이는 정확한 chain rule이며 KV 분리나 truncated BPTT가 아니다. head는 반드시 고정되어야 한다.
    gradient = torch.zeros_like(hidden)
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    for part in token_slices(mask.shape[1], token_chunk_size):
        n = int(mask[:, part].sum().item())
        if not n:
            continue
        leaf = hidden[:, part].detach().requires_grad_(True)
        logits = head_logits(model, leaf)
        if not torch.isfinite(logits).all():
            raise ValueError('non-finite logits')
        loss = topk_tail_cross_entropy(logits, cache['indices'][:, part], cache['probabilities'][:, part], mask[:, part], vocab_chunk_size)
        weighted = loss * (n / count)
        if not torch.isfinite(weighted):
            raise ValueError('non-finite distillation loss')
        gradient[:, part] = torch.autograd.grad(weighted, leaf)[0]
        loss_sum += weighted.detach()
    hidden.backward(gradient)
    return loss_sum


def openbonsai_token_losses(logits, indices, teacher_logp):
    """OpenBonsai kd_chunk_loss를 토큰별로 분해한다 (2026-11-13)."""
    if logits.shape[:-1] != indices.shape[:-1] or indices.shape != teacher_logp.shape:
        raise ValueError('incompatible logits and teacher cache')
    if not torch.isfinite(logits).all() or not torch.isfinite(teacher_logp).all():
        raise ValueError('non-finite teacher cache or logits')
    indices = indices.long()
    if ((indices < 0) | (indices >= logits.shape[-1])).any():
        raise ValueError('invalid top-k indices')
    ordered = indices.sort(-1).values
    if (ordered[..., 1:] == ordered[..., :-1]).any():
        raise ValueError('duplicate top-k indices')
    logq = logits.float().log_softmax(-1).gather(-1, indices)
    p = teacher_logp.float().exp()
    tail = (1 - p.sum(-1)).clamp_min(0)
    log_tail = torch.log(-torch.expm1(logq.logsumexp(-1).clamp_max(-1e-6)))
    return -(p * logq).sum(-1) - tail * log_tail


@torch.no_grad()
def dust_teacher_cache(model, hidden, input_ids, attention_mask, loss_mask, k, token_chunk_size):
    from .sequence import head_logits, token_slices
    if hidden.shape[:-1] != input_ids.shape or input_ids.shape != attention_mask.shape or input_ids.shape != loss_mask.shape or input_ids.shape[-1] < 2:
        raise ValueError('incompatible teacher inputs')
    indices, logps = [], []
    for part in token_slices(input_ids.shape[-1] - 1, token_chunk_size):
        logits = head_logits(model, hidden[:, part]).float()
        if not torch.isfinite(logits).all() or not 1 <= k <= logits.shape[-1]:
            raise ValueError('non-finite logits or invalid top-k')
        logp, index = logits.log_softmax(-1).topk(k, dim=-1)
        indices.append(index.cpu())
        logps.append(logp.half().cpu())
        from .progress import report
        report('task_progress', processed_tokens=part.stop, total_tokens=input_ids.shape[-1] - 1)
    mask = attention_mask[:, :-1].bool() & attention_mask[:, 1:].bool() & loss_mask[:, 1:].bool()
    return {'indices': torch.cat(indices, 1), 'log_probabilities': torch.cat(logps, 1),
            'labels': input_ids[:, 1:].cpu(), 'mask': mask.cpu()}


@torch.no_grad()
def dust_chunked_losses(model, hidden, cache, token_chunk_size):
    from .sequence import head_logits, token_slices
    mask = cache['mask'].bool()
    if not mask.any() or hidden.shape[1] != mask.shape[1] + 1:
        raise ValueError('invalid or empty distillation mask')
    losses = []
    for part in token_slices(mask.shape[1], token_chunk_size):
        value = openbonsai_token_losses(head_logits(model, hidden[:, part]),
                                        cache['indices'][:, part], cache['log_probabilities'][:, part])
        losses.append(torch.where(mask[:, part], value, 0))
    return torch.cat(losses, dim=1)
