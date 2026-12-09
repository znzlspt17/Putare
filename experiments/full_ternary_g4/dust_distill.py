"""Forward-only Dust updates for Putare 18's newly ternarized weights."""

import math
import tempfile

import torch
import torch.nn.functional as F


def _validate_recipe(recipe):
    if set(recipe) != {'nrep', 'draws', 'sigma', 'lr', 'momentum'}:
        raise ValueError('invalid Dust recipe')
    nrep, draws = recipe['nrep'], recipe['draws']
    if type(nrep) is not int or nrep < 2 or type(draws) is not int or draws < nrep or draws % nrep:
        raise ValueError('Dust draws must be positive multiples of nrep >= 2')
    for name in ('sigma', 'lr', 'momentum'):
        value = recipe[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError('invalid Dust optimizer parameters')
    if recipe['sigma'] <= 0 or recipe['lr'] <= 0 or not 0 <= recipe['momentum'] < 1:
        raise ValueError('invalid Dust optimizer parameters')


def _sites(model, quant):
    sites = [(name, module) for name, module in model.named_modules()
             if isinstance(module, (quant.TernaryLinear, quant.TiedEmbedding, quant.TiedHead))]
    if not sites or any('.experts.' in f'.{name}.' for name, _ in sites):
        raise ValueError('invalid target sites or routed expert included')
    embedding = [module for _, module in sites if isinstance(module, quant.TiedEmbedding)]
    head = [module for _, module in sites if isinstance(module, quant.TiedHead)]
    if len(embedding) != 1 or len(head) != 1 or embedding[0].packed is not head[0].packed:
        raise ValueError('embedding and head must share exactly one packed matrix')
    for _, module in sites:
        if not isinstance(module.packed, quant.PackedTernary) or module.packed.log_mult.dtype != torch.float32:
            raise ValueError('invalid packed FP32 target')
    return sites


def dust_optimizer(model, quant, recipe):
    _validate_recipe(recipe)
    sites = _sites(model, quant)
    selected = {id(module.packed.log_mult) for _, module in sites}
    named = {name: value for name, value in model.named_parameters() if id(value) in selected}
    if len(named) != len(selected):
        raise ValueError('Dust scale inventory mismatch')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch.optim.SGD(list(named.values()), lr=float(recipe['lr']), momentum=float(recipe['momentum'])), named


def _token_losses(logits, indices, probabilities, mask):
    if logits.shape[:-1] != mask.shape or indices.shape[:-1] != mask.shape or indices.shape != probabilities.shape:
        raise ValueError('teacher cache shape mismatch')
    vocab = logits.shape[-1]
    if not torch.isfinite(logits).all() or not torch.isfinite(probabilities).all():
        raise ValueError('non-finite teacher or student distribution')
    indices = indices.long()
    if bool(((indices < 0) | (indices >= vocab)).any()):
        raise ValueError('teacher token index out of bounds')
    ordered = indices.sort(-1).values
    if bool((ordered[..., 1:] == ordered[..., :-1]).any()):
        raise ValueError('duplicate teacher token indices')
    prob = probabilities.float()
    if bool((prob < 0).any()) or bool((prob.sum(-1) > 1.00001).any()):
        raise ValueError('invalid teacher probabilities')
    scores = logits.float()
    denominator = torch.logsumexp(scores, dim=-1)
    selected = scores.gather(-1, indices)
    tail = (1 - prob.sum(-1)).clamp_min(0)
    if indices.shape[-1] == vocab:
        if bool((tail > 1e-6).any()):
            raise ValueError('nonzero teacher tail for full vocabulary')
        tail_loss = torch.zeros_like(tail)
    else:
        excluded = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
        tail_logsumexp = torch.logsumexp(scores.masked_fill(excluded, -torch.inf), dim=-1)
        tail_loss = tail * (denominator - tail_logsumexp)
    return ((prob * (denominator.unsqueeze(-1) - selected)).sum(-1) + tail_loss) * mask


def _decode_codes(packed, begin, end):
    data = packed.packed_codes[begin:end]
    values = torch.stack(tuple((data >> shift) & 3 for shift in (0, 2, 4, 6)), dim=-1)
    values = values.reshape(end - begin, packed.width)
    return torch.where(values == 2, -torch.ones_like(values, dtype=torch.int8), values.to(torch.int8)).float()


def _linear_projection(packed, inputs, error, quant, gradient):
    x = quant.rotate(inputs.float(), packed.signs).reshape(-1, packed.width)
    error = error.reshape(-1, packed.rows).float()
    for begin in range(0, packed.rows, packed.chunk_rows):
        end = min(begin + packed.chunk_rows, packed.rows)
        product = (error[:, begin:end].T @ x).reshape(end - begin, -1, 64)
        codes = _decode_codes(packed, begin, end).reshape_as(product)
        scales = packed.s0[begin:end] * packed.log_mult[begin:end].exp()
        gradient[begin:end].add_((product * codes).sum(-1) * scales)


def _embedding_projection(module, inputs, error, quant, gradient):
    packed = module.packed
    ids = inputs.reshape(-1).long()
    rotated_error = quant.rotate(error.float().reshape(-1, packed.width), packed.signs)
    rotated_error = rotated_error * float(module.scale)
    for token in ids.unique().tolist():
        positions = ids == token
        code = _decode_codes(packed, token, token + 1).reshape(-1, 64)
        local = rotated_error[positions].sum(0).reshape(-1, 64)
        scale = packed.s0[token] * packed.log_mult[token].exp()
        gradient[token].add_((local * code).sum(-1) * scale)


@torch.no_grad()
def dust_step(model, quant, cache, optimizer, recipe, *, seed, token_chunk_size=16,
              decoder=None, head=None, progress=None, credit_mode='same_token',
              physical_draw_batch_size=1, capture_memory_budget=0):
    _validate_recipe(recipe)
    if credit_mode not in ('same_token', 'causal_suffix'):
        raise ValueError('invalid Dust credit mode')
    sites = _sites(model, quant)
    expected = {id(module.packed.log_mult) for _, module in sites}
    actual = [parameter for group in optimizer.param_groups for parameter in group['params']]
    if len(actual) != len(expected) or {id(parameter) for parameter in actual} != expected:
        raise ValueError('Dust optimizer does not match target scales')
    if not isinstance(optimizer, torch.optim.SGD) or any(
            group['lr'] != float(recipe['lr']) or group['momentum'] != float(recipe['momentum'])
            or group['weight_decay'] != 0 or group['dampening'] != 0 or group['nesterov']
            for group in optimizer.param_groups):
        raise ValueError('Dust optimizer parameters do not match recipe')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('all model parameters must be frozen during Dust')
    if not isinstance(token_chunk_size, int) or token_chunk_size <= 0:
        raise ValueError('invalid token chunk size')
    device = actual[0].device
    tokens = cache['input_ids'].to(device)
    mask = cache['mask'].to(device).bool()
    indices = cache['indices'].to(device)
    probabilities = cache['probabilities'].to(device)
    if tokens.ndim != 2 or tokens.shape[0] != 1 or mask.shape != (1, tokens.shape[1] - 1) or not bool(mask.any()):
        raise ValueError('Dust requires one aligned nonempty sequence')
    if decoder is None or head is None:
        from putare_ternary.sequence import decoder_hidden, head_logits
        decoder = decoder or (lambda ids, attention: decoder_hidden(model, ids, attention))
        head = head or (lambda hidden: head_logits(model, hidden))
    attention = cache.get('attention_mask', torch.ones_like(tokens)).to(device)
    if attention.shape != tokens.shape:
        raise ValueError('attention mask shape mismatch')
    valid = int(mask.sum())
    draws = recipe['draws']
    nrep = recipe['nrep']
    sigma = float(recipe['sigma'])
    if type(physical_draw_batch_size) is not int or not 1 <= physical_draw_batch_size <= nrep:
        raise ValueError('physical draw batch must be between one and nrep')
    if type(capture_memory_budget) is not int or capture_memory_budget < 0:
        raise ValueError('invalid Dust capture memory budget')
    gradients = {id(p): torch.zeros_like(p, dtype=torch.float32) for p in actual}
    site_norms = {}

    def evaluate(batch_size):
        hidden = decoder(tokens.expand(batch_size, -1), attention.expand(batch_size, -1))
        pieces = []
        for start in range(0, tokens.shape[1] - 1, token_chunk_size):
            end = min(start + token_chunk_size, tokens.shape[1] - 1)
            logits = head(hidden[:, start:end])
            pieces.append(_token_losses(
                logits,
                indices[:, start:end].expand(batch_size, -1, -1),
                probabilities[:, start:end].expand(batch_size, -1, -1),
                mask[:, start:end].expand(batch_size, -1),
            ))
        return torch.cat(pieces, dim=1)

    model.eval()
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    clean = evaluate(1)
    forward_count = 1
    decoder_calls = 1
    activation_spool_bytes = 0
    with tempfile.TemporaryFile() as spool:
        for site_index, (name, module) in enumerate(sites):
            site_gradient = torch.zeros_like(module.packed.log_mult, dtype=torch.float32)
            if progress is not None:
                progress({'site': name, 'index': site_index + 1, 'total': len(sites), 'draw': 0, 'draws': draws})
            for batch in range(0, draws, nrep):
                entries = []
                rewards = []
                retained_bytes = 0
                for begin in range(0, nrep, physical_draw_batch_size):
                    count = min(physical_draw_batch_size, nrep - begin)
                    captures = []
                    generators = [
                        torch.Generator(device=device).manual_seed((int(seed) + site_index * draws + batch + draw) % 2**64)
                        for draw in range(begin, begin + count)
                    ]

                    def perturb(_module, args, output):
                        nonlocal retained_bytes, activation_spool_bytes
                        original_shape = output.shape
                        features = output.shape[-1]
                        if output.ndim == 2 and output.shape[0] % count == 0:
                            output = output.reshape(count, -1, features)
                        elif output.ndim != 3 or output.shape[0] != count:
                            raise ValueError(f'Dust activation has incorrect draw axis: {name}')
                        width = output.shape[1]
                        inputs = args[0].detach()
                        embedding = isinstance(module, quant.TiedEmbedding)
                        elements = 1 if embedding else inputs.shape[-1]
                        if inputs.numel() != count * width * elements:
                            raise ValueError(f'Dust projection input shape differs from activation: {name}')
                        inputs = inputs.reshape(count, width) if embedding else inputs.reshape(count, width, elements)
                        noise = torch.stack([
                            torch.randn(output.shape[1:], generator=generator, device=output.device, dtype=output.dtype)
                            for generator in generators
                        ])
                        size = inputs.numel() * inputs.element_size() + noise.numel() * noise.element_size()
                        if retained_bytes + size <= capture_memory_budget:
                            captures.append((inputs.clone(), noise))
                            retained_bytes += size
                        else:
                            offset = spool.tell()
                            torch.save((inputs.cpu(), noise.cpu()), spool)
                            captures.append(offset)
                            activation_spool_bytes += spool.tell() - offset
                        return (output + sigma * noise).reshape(original_shape)

                    hook = module.register_forward_hook(perturb)
                    try:
                        perturbed = evaluate(count)
                    finally:
                        hook.remove()
                    if not captures:
                        raise ValueError(f'Dust target was not executed: {name}')
                    entries.append((begin, count, captures))
                    rewards.append(clean - perturbed)
                    forward_count += count
                    decoder_calls += 1
                    if progress is not None:
                        progress({'site': name, 'index': site_index + 1, 'total': len(sites),
                                  'draw': batch + begin + count, 'draws': draws})
                rewards = torch.cat(rewards)
                centered = rewards - rewards.mean(0, keepdim=True)
                if credit_mode == 'causal_suffix' and not isinstance(module, quant.TiedHead):
                    centered = centered.flip(-1).cumsum(-1).flip(-1)
                centered = F.pad(centered, (0, 1))
                for begin, count, captures in entries:
                    position = 0
                    for capture in captures:
                        if isinstance(capture, int):
                            spool.seek(capture)
                            inputs, noise = torch.load(spool, map_location='cpu', weights_only=True)
                            inputs, noise = inputs.to(device), noise.to(device)
                        else:
                            inputs, noise = capture
                        width = noise.shape[1]
                        reward = centered[begin:begin + count, position:position + width]
                        if reward.shape[1] != width:
                            raise ValueError(f'Dust activation length mismatch: {name}')
                        error = -reward.unsqueeze(-1) * noise.float() / (sigma * draws * valid)
                        if isinstance(module, quant.TiedEmbedding):
                            _embedding_projection(module, inputs, error, quant, site_gradient)
                        else:
                            _linear_projection(module.packed, inputs, error, quant, site_gradient)
                        position += width
                spool.seek(0)
                spool.truncate()
            if not torch.isfinite(site_gradient).all():
                raise ValueError(f'non-finite Dust gradient: {name}')
            gradients[id(module.packed.log_mult)].add_(site_gradient)
            site_norms[name] = float(site_gradient.norm())
    optimizer.zero_grad(set_to_none=True)
    for param in actual:
        param.grad = gradients[id(param)]
    optimizer.step()
    if any(not bool(torch.isfinite(param).all()) or not bool(torch.isfinite(param.exp()).all()) for param in actual):
        raise ValueError('non-finite Dust scale update')
    return {'loss': float(clean.sum() / valid), 'forward_count': forward_count,
            'updated_sites': len(sites), 'valid_tokens': valid, 'site_gradient_norms': site_norms,
            'credit_mode': credit_mode, 'decoder_calls': decoder_calls,
            'activation_spool_bytes': activation_spool_bytes}
