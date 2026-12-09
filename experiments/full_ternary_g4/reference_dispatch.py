"""Optional reference-expert dispatch with one device-to-host route copy per layer.

Only the routing indices move to CPU; expert arithmetic and accumulation remain
in the same expert order as the bundled Putare implementation.
"""
from contextlib import contextmanager
from types import MethodType
import torch


def _forward(module,hidden_states,top_k_index,top_k_weights):
    # `.to('cpu')` is the only device-to-host synchronization in routing.
    routes=top_k_index.detach().to(device='cpu').tolist()
    groups=[[] for _ in module.experts]
    for token,row in enumerate(routes):
        for slot,expert_id in enumerate(row):
            if 0<=expert_id<len(groups): groups[expert_id].append((token,slot))
    counts=[len(group) for group in groups]
    pairs=[pair for group in groups for pair in group]
    output=torch.zeros_like(hidden_states)
    if not pairs:return output
    # All token/slot pairs are transferred together; subsequent slices stay on device.
    indices=torch.tensor(pairs,dtype=torch.long,device=hidden_states.device)
    offset=0
    for expert_id,expert in enumerate(module.experts):
        end=offset+counts[expert_id]
        if end!=offset:
            token=indices[offset:end,0];position=indices[offset:end,1]
            expert._dust_token_ids=token
            try:
                contribution=expert(hidden_states[token])*top_k_weights[token,position,None]
            finally:
                del expert._dust_token_ids
            output.index_add_(0,token,contribution.to(output.dtype))
        offset=end
    return output


@contextmanager
def reference_dispatch(model, *, experts_type=None):
    """Temporarily optimize Putare TernaryExperts; restore instance state on exit.

    `experts_type` may specify the exact class explicitly; otherwise the bundled
    `putare_ternary.modeling_putare.TernaryExperts` class is used. Do not mutate
    or concurrently use the same model while the context is active.
    """
    if experts_type is None:
        from putare_ternary.modeling_putare import TernaryExperts
        experts_type=TernaryExperts
    modules=[m for m in model.modules() if isinstance(m,experts_type)]
    if not modules:raise ValueError('no matching reference expert modules')
    if any('_reference_dispatch_active' in m.__dict__ for m in modules):
        raise RuntimeError('reference dispatch already active')
    old=[]
    try:
        for module in modules:
            present='forward' in module.__dict__
            old.append((module,present,module.__dict__.get('forward')))
            module.forward=MethodType(_forward,module)
            module._reference_dispatch_active=True
        yield model
    finally:
        for module,present,forward in reversed(old):
            if present:module.forward=forward
            else:del module.forward
            del module._reference_dispatch_active
