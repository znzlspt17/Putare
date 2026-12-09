"""Forward-only Dust adapter for fixed ternary expert scales."""
import torch
import tempfile
from .sequence import decoder_hidden
from .training import dust_chunked_losses


def _centered_error(reward, noise, sigma):
    # 2026-11-13: 공식 direct_errors와 같은 nrep 중심화 및 native dtype 축약이다.
    centered = reward - reward.mean(0, keepdim=True)
    return -torch.einsum('nt,nto->to', centered.to(noise.dtype), noise).float() / sigma


def _site_noise_mask(ids, attention, width, kind, logical_intermediate):
    mask = attention.reshape(-1)[ids].bool().unsqueeze(-1)
    if kind == 'gate_up':
        if width % 2:
            raise ValueError('gate/up width must be even')
        half = width // 2
        columns = torch.arange(width, device=ids.device) % half
        mask = mask & (columns < logical_intermediate).unsqueeze(0)
    return mask


def validate_recipe(recipe, layer_count):
    if not isinstance(recipe, dict) or set(recipe) != {'draws', 'nrep', 'sigma', 'lr', 'momentum'}:
        raise ValueError('dust_recipe requires draws, nrep, sigma, lr, momentum')
    nrep = recipe['nrep']
    if type(nrep) is not int or nrep < 2:
        raise ValueError('Dust nrep must be an integer >= 2')
    if not isinstance(recipe['draws'], dict) or set(recipe['draws']) != {'gate_up', 'down'}:
        raise ValueError('Dust draws requires gate_up and down lists')
    for values in recipe['draws'].values():
        if not isinstance(values, list) or len(values) != layer_count or any(type(v) is not int or v <= 0 or v % nrep for v in values):
            raise ValueError('Dust draws must be positive nrep multiples per layer')
    import math
    for name in ('sigma', 'lr', 'momentum'):
        if isinstance(recipe[name], bool) or not isinstance(recipe[name], (float, int)) or not math.isfinite(recipe[name]):
            raise ValueError('invalid Dust recipe number')
    if recipe['sigma'] <= 0 or recipe['lr'] <= 0 or not 0 <= recipe['momentum'] < 1:
        raise ValueError('invalid Dust optimizer parameters')


def _layers(model):
    base = getattr(model, 'base', model)
    return base.model.layers


@torch.no_grad()
def _project(linear, x, error):
    # 2026-11-13: 코드와 scale을 고정한 상태의 국소 선형 도함수만 직접 적용한다.
    # 현재 expert 한 개의 FP32 임시 행렬만 만들고 그룹 축을 한 번에 축약한다.
    # 모델 전체 gradient나 token×output×group 텐서를 보관하지 않는다.
    device = linear.s0.device
    codes = linear.codes.to(device=device, dtype=torch.float32)
    scales = linear.s0.float() * linear.log_mult.float().exp()
    x = x.to(device=device, dtype=torch.float32)
    error = error.to(device=device, dtype=torch.float32)
    # 2026-11-14: 하나의 expert에 한해 전체 GEMM을 계산한 뒤 그룹별로 축약한다.
    product = (error.T @ x).reshape(scales.shape[0], scales.shape[1], linear.group)
    return (product * codes.reshape_as(product)).sum(-1) * scales


@torch.no_grad()
def _routed_projection(linear, ids, x, noise, centered_rewards, length, sigma):
    # 2026-11-14: 라우팅된 실제 행만 각 draw/token의 중앙화 보상과 곱한다.
    # 해당 expert가 선택되지 않은 draw는 기여 0이며 active 행만 재중앙화하지 않는다.
    device = linear.s0.device
    ids = ids.to(device=device)
    reward = centered_rewards.to(device=device)[ids.div(length, rounding_mode='floor'), ids.remainder(length)]
    noise = noise.to(device=device)
    error = -(reward.to(noise.dtype).unsqueeze(-1) * noise).float() / sigma
    return _project(linear, x, error)


@torch.no_grad()
def dust_optimizer(model, recipe):
    layers = _layers(model)
    validate_recipe(recipe, len(layers))
    params = []
    for layer in layers:
        for expert in layer.experts.experts:
            params.extend((expert.gate_up.log_mult, expert.down.log_mult))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # torch SGD consumes explicit forward-only estimates; requires_grad is never needed.
    optimizer = getattr(model, '_dust_optimizer', None)
    import json
    recipe_id = json.dumps(recipe, sort_keys=True, separators=(',', ':'))
    if optimizer is None:
        optimizer = torch.optim.SGD(params, lr=float(recipe['lr']), momentum=float(recipe['momentum']))
        model._dust_optimizer = optimizer
        model._dust_recipe_id = recipe_id
    elif model._dust_recipe_id != recipe_id:
        raise ValueError('Dust recipe changed; use a new run')
    return optimizer, params


@torch.no_grad()
def dust_step(model, cache, recipe, token_chunk_size=128, *, physical_draw_batch_size=2, weight_cache=False):
    nrep = recipe.get('nrep')
    if (type(physical_draw_batch_size) is not int or type(nrep) is not int or
            nrep < 2 or physical_draw_batch_size < nrep or physical_draw_batch_size % nrep):
        raise ValueError('physical draw batch size must be a positive multiple of nrep')
    from contextlib import nullcontext
    if weight_cache:
        from .quantization import ternary_weight_cache
        context = ternary_weight_cache(model, enabled=True)
    else:
        context = nullcontext()
    # cache는 SGD 업데이트 전에 해제해야 다음 업데이트가 오래된 scale을 읽지 않는다.
    with context as cache_stats:
        result = _dust_step(model, cache, recipe, token_chunk_size, physical_draw_batch_size)
    result['physical_draw_batch_size'] = physical_draw_batch_size
    result.update({key: cache_stats[key] if cache_stats is not None else 0
                   for key in ('peak_cached_bytes', 'peak_codes_bytes', 'peak_weight_bytes')})
    result['weight_cache_max_bytes']=cache_stats.get('max_bytes') if cache_stats is not None else 0
    result['weight_cache_budget_misses']=cache_stats.get('budget_misses',0) if cache_stats is not None else 0
    optimizer, params = dust_optimizer(model, recipe)
    optimizer.step()
    for param in params:
        if not torch.isfinite(param).all() or not torch.isfinite(param.exp()).all():
            raise ValueError('non-finite scale after Dust update')
    return result


@torch.no_grad()
def _dust_step(model, cache, recipe, token_chunk_size, physical_draw_batch_size):
    """One Dust population update; every site estimate uses the same frozen state."""
    model.eval()
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    layers = _layers(model)
    optimizer, params = dust_optimizer(model, recipe)
    if cache['input_ids'].shape[0] != 1:
        raise ValueError('Dust currently requires microbatch size 1')
    valid = int(cache['mask'].sum())
    if not valid:
        raise ValueError('no valid distillation tokens')
    optimizer.zero_grad(set_to_none=True)
    gradients = {id(param): torch.zeros_like(param, dtype=torch.float32) for param in params}
    tokens, attention = cache['input_ids'], cache['attention_mask']
    forward_count = 1
    peak_cpu_cache_bytes = 0
    from .progress import report
    # 2026-11-14: 긴 전체 문맥의 모든 activation을 RAM에 고정하지 않도록
    # 한 번의 clean forward에서 임시 파일에 저장하고 각 위치를 소비할 때 읽는다.
    # 임시 파일은 예외를 포함해 업데이트가 끝나면 닫히며 checkpoint에 속하지 않는다.
    with tempfile.TemporaryFile() as spool:
        captures = {}
        hooks = []
        def capture(layer_index, kind, expert_id, expert):
            def hook(linear, args, out):
                ids = expert._dust_token_ids.detach().cpu().clone()
                value = args[0].detach().cpu().contiguous()
                offset = spool.tell()
                payload = value.view(torch.uint8).numpy().tobytes()
                spool.write(payload)
                captures[(layer_index, kind, expert_id)] = (ids, offset, len(payload), value.shape, value.dtype)
            return hook
        try:
            for layer_index, layer in enumerate(layers):
                for eid, expert in enumerate(layer.experts.experts):
                    for kind in ('gate_up', 'down'):
                        hooks.append(getattr(expert, kind).register_forward_hook(capture(layer_index, kind, eid, expert)))
            hidden = decoder_hidden(model, tokens, attention)
            clean_loss = dust_chunked_losses(model, hidden, cache, token_chunk_size)
        finally:
            for hook in hooks:
                hook.remove()
        activation_spool_bytes = spool.tell()
        clean_total = clean_loss.sum() / valid
        nrep = recipe['nrep']
        decoder_calls = 1
        routed_projection_count = 0
        length = tokens.shape[1]
        for layer_index, layer in enumerate(layers):
            for kind in ('gate_up', 'down'):
                experts = layer.experts.experts
                site = {eid: captures[(layer_index, kind, eid)]
                        for eid in range(len(experts)) if (layer_index, kind, eid) in captures}
                # 동일한 행뿐 아니라 입력 값까지 일치할 때만 clean activation을 재사용한다.
                raw_inputs = {}
                site_ids = {}
                for eid, (ids, offset, size, shape, dtype) in site.items():
                    spool.seek(offset)
                    payload = bytearray(spool.read(size))
                    if len(payload) != size:
                        raise RuntimeError('incomplete clean activation spool')
                    raw_inputs[eid] = torch.frombuffer(payload, dtype=dtype).reshape(shape).to(experts[eid].gate_up.s0.device)
                    site_ids[eid] = ids.to(raw_inputs[eid].device)
                    peak_cpu_cache_bytes = max(peak_cpu_cache_bytes, size)
                draws = recipe['draws'][kind][layer_index]
                report('task_progress', layer=layer_index + 1, layers=len(layers), projection=kind, draw=0, draws=draws)
                errors = {}
                # 2026-11-14: 물리 배치를 늘려도 논리 nrep 쌍별 보상 중심화와 잔여 draw를 보존한다.
                for batch_start in range(0, draws, physical_draw_batch_size):
                    batch_draws = min(physical_draw_batch_size, draws - batch_start)
                    batched_tokens = tokens.expand(batch_draws, -1)
                    batched_attention = attention.expand(batch_draws, -1)
                    batched_cache = dict(cache)
                    for key in ('indices', 'log_probabilities', 'mask'):
                        batched_cache[key] = cache[key].expand(batch_draws, *cache[key].shape[1:])
                    report('task_progress', layer=layer_index + 1, layers=len(layers), projection=kind, draw=batch_start + batch_draws, draws=draws)
                    noises = {}
                    hooks = []
                    def jitter(expert_id, expert):
                        def hook(linear, args, output):
                            ids = expert._dust_token_ids
                            original = site_ids.get(expert_id)
                            expected = torch.cat([original + i * length for i in range(batch_draws)]) if original is not None else None
                            same = expected is not None and torch.equal(ids, expected)
                            if same:
                                raw = raw_inputs[expert_id]
                                same = torch.equal(args[0].reshape(batch_draws, *raw.shape), raw.unsqueeze(0).expand(batch_draws, *raw.shape))
                            noise = torch.randn(output.shape, device=output.device, dtype=output.dtype)
                            mask = _site_noise_mask(ids, batched_attention, output.shape[-1], kind, expert.logical_intermediate)
                            noise = noise * mask
                            if same:
                                noises[expert_id] = (ids, noise.reshape(batch_draws, original.numel(), output.shape[-1]), None)
                            else:
                                actual = linear.rotate_input(args[0]).float()
                                noises[expert_id] = (ids, noise, actual)
                            return output + float(recipe['sigma']) * noise
                        return hook
                    try:
                        for eid, expert in enumerate(experts):
                            hooks.append(getattr(expert, kind).register_forward_hook(jitter(eid, expert)))
                        hidden = decoder_hidden(model, batched_tokens, batched_attention)
                        perturbed = dust_chunked_losses(model, hidden, batched_cache, token_chunk_size)
                        forward_count += batch_draws
                        decoder_calls += 1
                    finally:
                        for hook in hooks:
                            hook.remove()
                    rewards = clean_loss - perturbed
                    # 마지막 activation에는 예측 대상이 없으므로 reward 0을 부여한다.
                    rewards = torch.nn.functional.pad(rewards, (0, 1))
                    grouped = rewards.reshape(batch_draws // nrep, nrep, -1)
                    centered = (grouped - grouped.mean(1, keepdim=True)).reshape_as(rewards)
                    for eid, (routed, noise, actual) in noises.items():
                        linear = getattr(experts[eid], kind)
                        device = linear.s0.device
                        if actual is None:
                            ids = site_ids[eid]
                            reward = rewards[:, ids].to(device=device)
                            error = sum((_centered_error(reward[j:j+nrep], noise[j:j+nrep], float(recipe['sigma']))
                                         for j in range(0, batch_draws, nrep)))
                            if eid not in errors:
                                errors[eid] = torch.zeros_like(error)
                            errors[eid].add_(error)
                        else:
                            estimate = _routed_projection(linear, routed, actual, noise, centered, length, float(recipe['sigma']))
                            gradients[id(linear.log_mult)].add_(estimate / draws / valid)
                            routed_projection_count += 1
                for eid, error in errors.items():
                    linear = getattr(experts[eid], kind)
                    x = linear.rotate_input(raw_inputs[eid]).float()
                    gradients[id(linear.log_mult)].add_(_project(linear, x, error / draws) / valid)
    for param in params:
        gradient = gradients[id(param)]
        if not torch.isfinite(gradient).all():
            raise ValueError('non-finite Dust estimate')
        param.grad = gradient
    return {'loss': float(clean_total), 'forward_count': forward_count, 'decoder_calls': decoder_calls,
            'activation_spool_bytes': activation_spool_bytes, 'valid_tokens': valid,
            'routed_projection_count': routed_projection_count,
            'peak_cpu_cache_bytes': peak_cpu_cache_bytes}
