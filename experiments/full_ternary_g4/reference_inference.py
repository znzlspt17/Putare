"""추론에서만 고정 expert 및 dense packed 가중치를 재사용한다."""
from contextlib import contextmanager
from types import MethodType
import sys
import torch

try:
    from putare_ternary.quantization import ternary_weight_cache
except ModuleNotFoundError as exc:
    if exc.name != 'putare_ternary': raise
    from experiments.expert80_ternary.putare_ternary.quantization import ternary_weight_cache
try:
    from quant import PackedTernary
except ModuleNotFoundError as exc:
    if exc.name != 'quant': raise
    from experiments.full_ternary_g4.quant import PackedTernary


def _loaded_types(names, class_name, default=None):
    result=[] if default is None else [default]
    for name in names:
        module=sys.modules.get(name)
        cls=getattr(module,class_name,None) if module is not None else None
        if isinstance(cls,type) and cls not in result: result.append(cls)
    return tuple(result)


def _expert_cache_for(modules):
    # 동일 소스가 두 import 경로로 적재될 수 있어 모델에 실제 들어 있는 클래스를 기준으로 선택한다.
    choices=[]
    for name in ('putare_ternary.quantization','experiments.expert80_ternary.putare_ternary.quantization'):
        module=sys.modules.get(name)
        cls=getattr(module,'TernaryLinear',None) if module is not None else None
        if isinstance(cls,type) and any(isinstance(item,cls) for item in modules):
            choices.append(module.ternary_weight_cache)
    if len(choices)>1: raise RuntimeError('mixed expert module identities are unsupported')
    return choices[0] if choices else ternary_weight_cache


def _identity(module):
    parts=[]
    for name in ('packed_codes','s0','log_mult','signs'):
        tensor=getattr(module,name)
        try: version=tensor._version
        except RuntimeError as exc:
            raise RuntimeError('fixed-scale cache requires versioned tensors') from exc
        parts.append((id(tensor),version,tensor.device,tensor.dtype,tuple(tensor.shape)))
    return (module.rows,module.width,module.chunk_rows,tuple(parts))


@contextmanager
def reference_cache(model, *, expert_max_bytes=40*1024**3, packed_max_bytes=8*1024**3):
    """고정 모델에서 원본 연산을 유지하며 48 GiB 이하의 캐시 예산을 분할한다."""
    for value in (expert_max_bytes,packed_max_bytes):
        if type(value) is not int or value<0: raise ValueError('cache budgets must be non-negative integers')
    if expert_max_bytes+packed_max_bytes>48*1024**3: raise ValueError('cache budget exceeds 48 GiB')
    if torch.is_grad_enabled(): raise RuntimeError('reference cache requires no_grad')
    if model.training: raise RuntimeError('reference cache requires eval mode')
    all_modules=list(model.modules())
    packed_types=_loaded_types(('quant','experiments.full_ternary_g4.quant'),'PackedTernary',PackedTernary)
    modules=[x for x in all_modules if isinstance(x,packed_types)]
    expert_cache=_expert_cache_for(all_modules)
    if any(getattr(x,'_reference_cache_active',False) for x in modules): raise RuntimeError('reference cache already active')
    stats={'packed_bytes':0,'packed_peak_bytes':0,'packed_hits':0,'packed_budget_misses':0,
           'packed_max_bytes':packed_max_bytes,'expert_max_bytes':expert_max_bytes}
    chunks={}; patched=[]; hook=None
    def guard():
        if torch.is_grad_enabled(): raise RuntimeError('reference cache requires no_grad')
        if model.training: raise RuntimeError('reference cache requires eval mode')
    def prehook(_module,_args): guard()
    try:
        with expert_cache(model,enabled=True,max_bytes=expert_max_bytes) as expert_stats:
            stats['expert']=expert_stats
            hook=model.register_forward_pre_hook(prehook)
            for module in modules:
                original=module._rows
                old=module.__dict__.get('_rows',None)
                had_old='_rows' in module.__dict__
                identity=_identity(module)
                def cached_rows(self,indices,dtype,_original=original,_identity_before=identity):
                    guard()
                    if self.training: raise RuntimeError('reference cache requires eval mode')
                    if _identity(self)!=_identity_before: raise RuntimeError('packed weights or scales changed during cache')
                    # 임베딩의 텐서 인덱스나 다른 dtype은 기존 연산을 그대로 사용한다.
                    if not isinstance(indices,slice) or dtype != torch.float32:
                        return _original(indices,dtype)
                    start,stop,step=indices.indices(self.rows)
                    if step!=1 or start % self.chunk_rows or stop!=min(start+self.chunk_rows,self.rows):
                        return _original(indices,dtype)
                    key=(id(self),start,stop)
                    if key in chunks:
                        stats['packed_hits']+=1
                        return chunks[key]
                    result=_original(indices,dtype)
                    size=result.numel()*result.element_size()
                    if stats['packed_bytes']+size<=packed_max_bytes:
                        chunks[key]=result
                        stats['packed_bytes']+=size
                        stats['packed_peak_bytes']=max(stats['packed_peak_bytes'],stats['packed_bytes'])
                    else: stats['packed_budget_misses']+=1
                    return result
                module._rows=MethodType(cached_rows,module)
                module._reference_cache_active=True
                patched.append((module,had_old,old))
            yield stats
    finally:
        if hook is not None: hook.remove()
        for module,had_old,old in reversed(patched):
            if had_old: module._rows=old
            else: delattr(module,'_rows')
            delattr(module,'_reference_cache_active')
        chunks.clear(); stats['packed_bytes']=0
