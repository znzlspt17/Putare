"""실험 18의 두 샘플 깊이별 동시 섭동 경로."""
import contextlib
import re
import time
from types import MethodType

import torch
import torch.nn.functional as F
import dust_distill as dd

MAX_CAPTURE_BYTES = 8 * 1024 ** 3


@contextlib.contextmanager
def _reuse_prefix(backbone, cut, prefix):
    old = []
    try:
        for layer in backbone.layers[:cut]:
            old.append((layer, 'forward' in layer.__dict__, layer.__dict__.get('forward')))
            layer.forward = MethodType(lambda self, hidden, *args, **kwargs: hidden, layer)
        yield prefix
    finally:
        for layer, present, value in reversed(old):
            if present:
                layer.forward = value
            else:
                del layer.forward


def _inventory(model, quant):
    sites = dd._sites(model, quant)
    backbone = model.base.model
    if len(backbone.layers) != 30:
        raise ValueError('depth grouping requires 30 decoder layers')
    if getattr(backbone.config, 'num_kv_shared_layers', 0):
        raise ValueError('depth grouping does not support shared KV')
    if getattr(backbone.config, 'hidden_size_per_layer_input', 0):
        raise ValueError('depth grouping does not support per-layer embeddings')
    if model.training or backbone.training:
        raise ValueError('depth grouping requires eval mode')
    groups = [[], [], []]
    head = None
    for i, (name, module) in enumerate(sites):
        if isinstance(module, quant.TiedHead):
            head = (i, name, module)
            continue
        if isinstance(module, quant.TiedEmbedding):
            band = 0
        else:
            match = re.search(r'\.layers\.(\d+)\.', name)
            if match is None or int(match.group(1)) >= 30:
                raise ValueError(f'unsupported Dust site: {name}')
            band = int(match.group(1)) // 10
        groups[band].append((i, name, module))
    if head is None or any(not g for g in groups):
        raise ValueError('incomplete depth grouping inventory')
    return sites, backbone, groups, head


def _capture_bytes(sites, groups, quant, tokens, vocab):
    positions = tokens - 1
    inputs = sum(tokens * (8 if isinstance(m, quant.TiedEmbedding) else 4 * m.packed.width)
                 for _, m in sites if not isinstance(m, quant.TiedHead))
    noise = max(sum(2 * tokens * (m.packed.width if isinstance(m, quant.TiedEmbedding)
                                else m.packed.rows) * 4 for _, _, m in group) for group in groups)
    return inputs + noise + 12 * positions * vocab + 2 * 128 * vocab * 4 + 2 * tokens * 2816 * 4


@torch.no_grad()
def warm_depth_grouped_projection(model, quant, tokens):
    """Warm the actual Q-shaped FP32 projection without changing model scales."""
    sites, _, groups, head = _inventory(model, quant)
    if type(tokens) is not int or tokens < 2:
        raise ValueError('tokens must be an integer >= 2')
    if _capture_bytes(sites, groups, quant, tokens, head[2].packed.rows) > MAX_CAPTURE_BYTES:
        raise ValueError('full sequence exceeds depth-grouped capture budget')
    q = next((m for n, m in sites if '.q_proj' in n), None)
    if q is None:
        raise ValueError('Q projection missing')
    p = q.packed
    x = torch.zeros((1, tokens, p.width), dtype=torch.float32, device=p.log_mult.device)
    e = torch.zeros((1, tokens, p.rows), dtype=torch.float32, device=p.log_mult.device)
    dd._linear_projection(p, x, e, quant, torch.zeros_like(p.log_mult))


@torch.no_grad()
def depth_grouped_step(model, quant, cache, optimizer, recipe, *, seed, progress=None):
    return _depth_grouped_step(model, quant, cache, optimizer, recipe, seed=seed,
                               progress=progress, expected_scales=236, require_hip=True)


@torch.no_grad()
def _depth_grouped_step(model, quant, cache, optimizer, recipe, *, seed, progress=None,
                        expected_scales=236, use_prefix=True, require_hip=False):
    dd._validate_recipe(recipe)
    if recipe['nrep'] != 2 or recipe['draws'] != 2:
        raise ValueError('depth grouping requires nrep=2 and draws=2')
    sites, backbone, groups, head = _inventory(model, quant)
    params = [p for g in optimizer.param_groups for p in g['params']]
    expected = {id(m.packed.log_mult) for _, m in sites}
    if len(expected) != expected_scales:
        raise ValueError(f'depth grouping requires {expected_scales} scale tensors')
    if len(params) != len(expected) or {id(p) for p in params} != expected:
        raise ValueError('Dust optimizer does not match target scales')
    if not isinstance(optimizer, torch.optim.SGD) or any(
        g['lr'] != float(recipe['lr']) or g['momentum'] != float(recipe['momentum'])
        or g['weight_decay'] or g['dampening'] or g['nesterov'] or g.get('maximize', False)
        for g in optimizer.param_groups):
        raise ValueError('Dust optimizer parameters do not match recipe')
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('all model parameters must be frozen during Dust')
    if require_hip and any(m.packed.linear_backend != 'hip' for _, m in sites):
        raise ValueError('depth grouping requires packed HIP backend')
    ids = cache['input_ids']
    mask = cache['mask']
    indices = cache['indices']
    probabilities = cache['probabilities']
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2 or mask.shape != (1, ids.shape[1]-1):
        raise ValueError('Dust requires one aligned nonempty sequence')
    if indices.ndim != 3 or indices.shape[:2] != mask.shape or probabilities.shape != indices.shape:
        raise ValueError('teacher cache shape mismatch')
    estimate = _capture_bytes(sites, groups, quant, ids.shape[1], head[2].packed.rows)
    if estimate > MAX_CAPTURE_BYTES:
        raise ValueError('full sequence exceeds depth-grouped capture budget')
    device = params[0].device
    ids, mask, indices, probabilities = (x.to(device) for x in (ids, mask, indices, probabilities))
    mask = mask.bool()
    if not bool(mask.any()):
        raise ValueError('Dust requires one aligned nonempty sequence')
    attn = cache.get('attention_mask', torch.ones_like(ids)).to(device)
    if attn.shape != ids.shape:
        raise ValueError('attention mask shape mismatch')
    valid, positions, sigma = int(mask.sum()), ids.shape[1]-1, float(recipe['sigma'])
    gradients = {id(p): torch.zeros_like(p) for p in params}
    cap = getattr(model.base.config, 'final_logit_softcapping', None)
    def loss(raw, sl):
        if cap is not None:
            raw = torch.tanh(raw / cap) * cap
        b = raw.shape[0]
        return dd._token_losses(raw, indices[:, sl].expand(b, -1, -1),
                                probabilities[:, sl].expand(b, -1, -1), mask[:, sl].expand(b, -1))
    def evaluate(hidden, retain=False):
        losses, logits = [], []
        for lo in range(0, positions, 128):
            sl = slice(lo, min(lo+128, positions))
            raw = model.base.lm_head(hidden[:, sl])
            losses.append(loss(raw, sl))
            if retain:
                logits.append(raw)
        return torch.cat(losses, 1), torch.cat(logits, 1) if retain else None
    def decode():
        return backbone(input_ids=ids.expand(2, -1), attention_mask=attn.expand(2, -1), use_cache=False).last_hidden_state
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    def timed(fn):
        sync(); start = time.perf_counter(); result = fn(); sync()
        return result, time.perf_counter()-start
    def generators(i):
        return [torch.Generator(device=device).manual_seed((int(seed)+2*i+j) % 2**64) for j in range(2)]
    start = time.perf_counter()
    captures, prefixes = {}, {}
    with contextlib.ExitStack() as stack:
        if use_prefix:
            for cut in (10, 20):
                def boundary(_module, args, cut=cut):
                    prefixes[cut] = args[0].detach()
                stack.callback(backbone.layers[cut].register_forward_pre_hook(boundary).remove)
        for group in groups:
            for _, name, module in group:
                def capture(_module, args, name=name):
                    captures[name] = args[0].reshape(2, ids.shape[1], -1)[:1].detach()
                stack.callback(module.register_forward_pre_hook(capture).remove)
        clean_pair, clean_s = timed(decode)
        hidden = clean_pair[:1]
        (clean_loss, clean_logits), clean_head_s = timed(lambda: evaluate(hidden, True))
    metrics = {'clean_decoder': clean_s, 'clean_head_loss': clean_head_s, 'groups': []}
    for band, group in enumerate(groups):
        cut = band * 10 if use_prefix else 0
        samples = {}
        with contextlib.ExitStack() as stack:
            for i, name, module in group:
                draws = generators(i)
                def inject(_module, _args, output, name=name, draws=draws):
                    v = output.reshape(2, -1, output.shape[-1])
                    noise = torch.stack([torch.randn(v.shape[1:], device=device, dtype=output.dtype, generator=g) for g in draws])
                    samples[name] = noise
                    return (v + sigma * noise).reshape_as(output)
                stack.callback(module.register_forward_hook(inject).remove)
            if cut:
                with _reuse_prefix(backbone, cut, prefixes[cut]) as prefix:
                    obs, decode_s = timed(lambda: backbone(inputs_embeds=prefix, attention_mask=attn.expand(2, -1), use_cache=False).last_hidden_state)
            else:
                obs, decode_s = timed(decode)
            (perturbed, _), head_s = timed(lambda: evaluate(obs))
        def project():
            reward = clean_loss - perturbed
            coefficient = -F.pad(reward-reward.mean(0, keepdim=True), (0, 1))/(sigma*2*valid)
            for _, name, module in group:
                error = (samples.pop(name).float()*coefficient[:, :, None]).sum(0, keepdim=True)
                x = captures.pop(name)
                grad = gradients[id(module.packed.log_mult)]
                if isinstance(module, quant.TiedEmbedding):
                    dd._embedding_projection(module, x.squeeze(-1), error, quant, grad)
                else:
                    dd._linear_projection(module.packed, x, error, quant, grad)
        _, projection_s = timed(project)
        metrics['groups'].append({'sites': len(group), 'skipped_layers': cut, 'decoder': decode_s,
                                  'head_loss': head_s, 'projection': projection_s})
        if progress:
            progress({'site': f'depth_{band*10}_{band*10+9}', 'index': band+1, 'total': 4, 'draw': 2, 'draws': 2})
    def head_projection():
        gen = generators(head[0])
        e = torch.empty((1, positions, head[2].packed.rows), dtype=torch.float32, device=device)
        for lo in range(0, positions, 16):
            sl = slice(lo, min(lo+16, positions))
            raw = clean_logits[:, sl]
            noise = torch.stack([torch.randn(raw.shape[1:], dtype=raw.dtype, device=device, generator=g) for g in gen])
            reward = clean_loss[:, sl]-loss(raw+sigma*noise, sl)
            coefficient = -(reward-reward.mean(0, keepdim=True))/(sigma*2*valid)
            e[:, sl] = (noise.float()*coefficient[:, :, None]).sum(0, keepdim=True)
        dd._linear_projection(head[2].packed, hidden[:, :positions], e, quant, gradients[id(head[2].packed.log_mult)])
    _, head_s = timed(head_projection)
    for p in params:
        if not bool(torch.isfinite(gradients[id(p)]).all()):
            raise RuntimeError('non-finite gradient')
    optimizer.zero_grad(set_to_none=True)
    for p in params:
        p.grad = gradients[id(p)]
    optimizer.step()
    sync()
    if progress:
        progress({'site': 'head', 'index': 4, 'total': 4, 'draw': 2, 'draws': 2})
    metrics.update(step_seconds=time.perf_counter()-start, head_scale_projection_seconds=head_s,
                   loss=float(clean_loss.sum()/valid), old_loss=float(clean_loss.sum()/valid),
                   scale_tensors=len(params), sites=len(sites),
                   valid_tokens=valid, decoder_calls=4, forward_count=8, credit_mode='same_token',
                   estimator='depth_grouped_simultaneous', estimated_capture_bytes=estimate)
    return metrics
