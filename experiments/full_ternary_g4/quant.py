"""Putare17 dense ternary research adapter; OpenBonsai 2-bit encoding."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
try:
    from putare_ternary.quantization import gptq_ternary as gptq_quantize
except ModuleNotFoundError as exc:
    if exc.name != 'putare_ternary': raise
    from experiments.expert80_ternary.putare_ternary.quantization import gptq_ternary as gptq_quantize

if __package__:
    from .gptq_format import GPTQ_FORMAT, PREVIOUS_GPTQ_FORMAT, SUPPORTED_GPTQ_FORMATS
else:
    from gptq_format import GPTQ_FORMAT, PREVIOUS_GPTQ_FORMAT, SUPPORTED_GPTQ_FORMATS

BLOCK=64
LEGACY_FORMAT='putare_dense_h64_g64_v1'

def _hadamard(x):
    if x.shape[-1] % BLOCK: raise ValueError('width must be divisible by 64')
    shape=x.shape; y=x.reshape(-1,BLOCK)
    for step in (1,2,4,8,16,32):
        p=y.reshape(-1,BLOCK//(step*2),2,step)
        y=torch.stack((p[:,:,0]+p[:,:,1],p[:,:,0]-p[:,:,1]),dim=2).reshape(-1,BLOCK)
    return (y/8).reshape(shape)

def rotate(x,signs):
    if signs.shape!=(x.shape[-1],): raise ValueError('invalid signs')
    return _hadamard(x*signs.to(device=x.device,dtype=x.dtype))

def inverse_rotate(x,signs):
    if signs.shape!=(x.shape[-1],): raise ValueError('invalid signs')
    return _hadamard(x)*signs.to(device=x.device,dtype=x.dtype)

def _pack(codes):
    if codes.ndim!=2 or codes.shape[1]%64 or not bool(((codes>=-1)&(codes<=1)).all()): raise ValueError('invalid codes')
    v=torch.where(codes==-1,2,codes).to(torch.uint8).reshape(-1,4)
    return v[:,0]|(v[:,1]<<2)|(v[:,2]<<4)|(v[:,3]<<6)

class PackedTernary(nn.Module):
    def __init__(self,codes,scales,signs,chunk_rows=1024):
        super().__init__()
        if codes.ndim!=2 or codes.shape[1]%64 or scales.shape!=(codes.shape[0],codes.shape[1]//64) or signs.shape!=(codes.shape[1],) or chunk_rows<=0: raise ValueError('invalid ternary shape')
        if not bool(torch.isfinite(scales).all()) or bool((scales<0).any()) or not bool(((signs==1)|(signs==-1)).all()): raise ValueError('invalid ternary scale or signs')
        self.rows,self.width=codes.shape;self.chunk_rows=chunk_rows;self.output_dtype=torch.float32
        self.register_buffer('packed_codes',_pack(codes).reshape(self.rows,self.width//4))
        self.register_buffer('s0',scales.detach().to(torch.float32))
        self.register_buffer('signs',signs.detach().to(torch.int8))
        self.log_mult=nn.Parameter(torch.zeros_like(self.s0,dtype=torch.float32))
    def _rows(self,indices,dtype):
        packed=self.packed_codes[indices]
        vals=torch.stack(tuple((packed>>shift)&3 for shift in (0,2,4,6)),dim=-1).reshape(*packed.shape[:-1],self.width)
        vals=torch.where(vals==2,-torch.ones_like(vals,dtype=torch.int8),vals.to(torch.int8))
        scales=(self.s0[indices]*self.log_mult[indices].exp()).repeat_interleave(64,dim=-1)
        return vals.to(dtype)*scales.to(dtype)
    def linear(self,x):
        rotated=rotate(x.float(),self.signs)
        backend=getattr(self,'linear_backend','reference')
        if backend=='hip':
            if torch.is_grad_enabled():
                raise RuntimeError('HIP packed linear requires forward-only evaluation')
            import packed_hip
            flat=rotated.reshape(-1,self.width).contiguous()
            result=packed_hip.linear(flat,self.packed_codes,self.s0,self.log_mult)
            if result.shape!=(flat.shape[0],self.rows): raise ValueError('invalid HIP packed output')
            return result.reshape(*x.shape[:-1],self.rows).to(x.dtype)
        if backend!='reference': raise ValueError('unknown packed linear backend')
        outputs=[]
        for start in range(0,self.rows,self.chunk_rows):
            end=min(start+self.chunk_rows,self.rows)
            def operation(x_, scale_, start_=start,end_=end):
                # checkpoint recomputes the bounded decoded weight during backward.
                return F.linear(x_, self._rows(slice(start_,end_),x_.dtype)+scale_.sum().to(x_.dtype)*0)
            if torch.is_grad_enabled():
                out=checkpoint(operation,rotated,self.log_mult[start:end],use_reentrant=False)
            else: out=operation(rotated,self.log_mult[start:end])
            outputs.append(out)
        return torch.cat(outputs,dim=-1).to(x.dtype)
    def embedding(self,ids,scale=1.0):
        w=self._rows(ids,torch.float32)
        return (inverse_rotate(w,self.signs)*scale).to(self.output_dtype)

class TernaryLinear(nn.Module):
    def __init__(self,packed): super().__init__();self.packed=packed
    def forward(self,x): return self.packed.linear(x)
class TiedEmbedding(nn.Module):
    def __init__(self,packed,scale=1.0): super().__init__();self.packed=packed;self.scale=scale
    def forward(self,ids): return self.packed.embedding(ids,self.scale)
class TiedHead(nn.Module):
    def __init__(self,packed): super().__init__();self.packed=packed
    def forward(self,x): return self.packed.linear(x)

def scale_parameters(model):
    return [p for n,p in model.named_parameters() if n.endswith('.log_mult') and p.requires_grad]

def set_linear_backend(model,backend):
    if backend not in ('reference','hip'): raise ValueError('unknown packed linear backend')
    for module in model.modules():
        if isinstance(module,PackedTernary): module.linear_backend=backend

class _StopCapture(Exception): pass

def load_teacher(path,device):
    try:
        from putare_ternary.modeling_putare import PutareForCausalLM
    except ModuleNotFoundError as exc:
        if exc.name != 'putare_ternary': raise
        from experiments.expert80_ternary.putare_ternary.modeling_putare import PutareForCausalLM
    model=PutareForCausalLM.from_pretrained(path,local_files_only=True).to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model

def _module(root,path):
    obj=root
    for part in path.split('.'): obj=getattr(obj,part)
    return obj

def _replace(root,path,value):
    name,_,leaf=path.rpartition('.')
    setattr(_module(root,name) if name else root,leaf,value)

def _targets(layer):
    groups=[]
    attention=layer.self_attn
    groups.append(['self_attn.'+n for n in ('q_proj','k_proj','v_proj') if getattr(attention,n,None) is not None])
    groups.append(['self_attn.o_proj'])
    groups.append(['router.proj','mlp.gate_proj','mlp.up_proj'])
    groups.append(['mlp.down_proj'])
    return groups

def _capture(model,layer,paths,factory,device):
    stats={}; handles=[]; active_mask=None
    def make_hook(path):
        def hook(module,args):
            x=args[0].detach().reshape(-1,args[0].shape[-1]).float()
            if active_mask is not None and x.shape[0]==active_mask.numel(): x=x[active_mask]
            if not x.numel(): return
            h=x.T@x
            if path not in stats: stats[path]=[h,x.shape[0]]
            else: stats[path][0].add_(h);stats[path][1]+=x.shape[0]
        return hook
    try:
        for path in paths: handles.append(_module(layer,path).register_forward_pre_hook(make_hook(path)))
        def stop(*_): raise _StopCapture()
        handles.append(layer.register_forward_hook(stop))
        with torch.no_grad():
            for batch in factory():
                if isinstance(batch,torch.Tensor): batch={'input_ids':batch}
                if not isinstance(batch,dict) or 'input_ids' not in batch: raise ValueError('calibration batches require input_ids')
                batch={k:v.to(device) for k,v in batch.items() if k in ('input_ids','attention_mask')}
                active_mask=batch.get('attention_mask')
                if active_mask is not None: active_mask=active_mask.reshape(-1).bool()
                try: model.base.model(**batch,use_cache=False)
                except _StopCapture: pass
        if set(stats)!=set(paths): raise ValueError('empty or missing calibration activations')
        return {p:h/n for p,(h,n) in stats.items()}
    finally:
        for h in handles: h.remove()

def _make_quant(weight,hessian,seed,chunk_rows=512,progress=None,row_indices=None):
    if weight.ndim!=2 or weight.shape[1]%64: raise ValueError('unsupported linear shape')
    gen=torch.Generator(device='cpu').manual_seed(seed)
    signs=(torch.randint(0,2,(weight.shape[1],),generator=gen,dtype=torch.int8)*2-1).to(weight.device)
    hr=rotate(rotate(hessian.float(),signs).T,signs).T
    inverse,dead=_gptq_inverse(hr,.01)
    packed=[];scales=[]
    row_count=weight.shape[0] if row_indices is None else row_indices.numel()
    for start in range(0,row_count,chunk_rows):
        block=weight[start:start+chunk_rows] if row_indices is None else weight[row_indices[start:start+chunk_rows]]
        w=rotate(block.detach().float(),signs)
        codes,s0=_gptq_with_inverse(w,inverse,dead,64)
        packed.append(_pack(codes).reshape(codes.shape[0],weight.shape[1]//4))
        scales.append(s0.float())
        if progress is not None:
            progress(min(start+chunk_rows,row_count),row_count)
    result=PackedTernary.__new__(PackedTernary); nn.Module.__init__(result)
    result.rows,result.width=row_count,weight.shape[1]; result.chunk_rows=chunk_rows
    result.register_buffer('packed_codes',torch.cat(packed));result.register_buffer('s0',torch.cat(scales))
    result.register_buffer('signs',signs);result.log_mult=nn.Parameter(torch.zeros_like(result.s0))
    result.output_dtype=weight.dtype
    return result

def _make_tied_quant(weight,head_h,frequencies,seed,progress=None):
    """공유 행렬의 각 토큰 행에 해당 lookup 및 출력 head 목적을 결합한다."""
    rows,width=weight.shape
    if (frequencies.shape!=(rows,) or frequencies.dtype not in (torch.int32,torch.int64)
            or bool((frequencies<0).any()) or not bool(frequencies.sum()>0)):
        raise ValueError('invalid calibration token frequencies')
    if head_h.shape!=(width,width) or not bool(torch.isfinite(head_h).all()) or not bool(head_h.trace()>0):
        raise ValueError('invalid tied head hessian')
    frequencies=frequencies.to(weight.device)
    head_h=head_h.to(device=weight.device,dtype=torch.float32)
    base=head_h/head_h.trace()
    identity=torch.eye(width,dtype=torch.float32,device=weight.device)
    total=int(frequencies.sum().item())
    codes=torch.empty((rows,width//4),dtype=torch.uint8,device=weight.device)
    scales=torch.empty((rows,width//64),dtype=torch.float32,device=weight.device)
    signs=None;completed=0
    # 같은 빈도는 같은 Hessian을 갖는다. 실제 lookup의 토큰 빈도는 행마다 다르다.
    for count in frequencies.unique(sorted=True):
        positions=(frequencies==count).nonzero(as_tuple=True)[0]
        hessian=base+identity*(rows*int(count.item())/(total*width))
        def report(done,_total):
            if progress is not None: progress(completed+done,rows)
        packed=_make_quant(weight,hessian,seed,chunk_rows=4096,progress=report,row_indices=positions)
        if signs is None: signs=packed.signs
        elif not torch.equal(signs,packed.signs): raise ValueError('tied rotation changed')
        codes[positions]=packed.packed_codes
        scales[positions]=packed.s0
        completed+=positions.numel()
    result=PackedTernary.__new__(PackedTernary);nn.Module.__init__(result)
    result.rows,result.width=rows,width;result.chunk_rows=4096;result.output_dtype=weight.dtype
    result.register_buffer('packed_codes',codes);result.register_buffer('s0',scales)
    result.register_buffer('signs',signs);result.log_mult=nn.Parameter(torch.zeros_like(scales))
    return result

def _snapshot(module):
    return {'rows':module.rows,'width':module.width,'chunk_rows':module.chunk_rows,'output_dtype':str(module.output_dtype),
            'packed_codes':module.packed_codes.detach().cpu(),'s0':module.s0.detach().cpu(),
            'signs':module.signs.detach().cpu(),'log_mult':module.log_mult.detach().cpu()}

def _restore(state,device):
    rows,width=state['rows'],state['width']; p=state['packed_codes'];s=state['s0'];sign=state['signs'];mult=state['log_mult']
    if not isinstance(rows,int) or not isinstance(width,int) or rows<=0 or width<=0 or width%64 or p.dtype!=torch.uint8 or p.shape!=(rows,width//4) or s.dtype!=torch.float32 or s.shape!=(rows,width//64) or mult.dtype!=torch.float32 or mult.shape!=s.shape or sign.dtype!=torch.int8 or sign.shape!=(width,): raise ValueError('invalid quant artifact')
    if not bool(torch.isfinite(s).all()) or bool((s<0).any()) or not bool(torch.isfinite(mult).all()) or not bool(((sign==1)|(sign==-1)).all()): raise ValueError('invalid quant artifact values')
    for shift in (0,2,4,6):
        if bool((((p>>shift)&3)==3).any()): raise ValueError('reserved code')
    dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32,'torch.float16':torch.float16}.get(state['output_dtype'])
    if dtype is None: raise ValueError('invalid quant dtype')
    obj=PackedTernary.__new__(PackedTernary);nn.Module.__init__(obj);obj.rows=rows;obj.width=width;obj.chunk_rows=int(state['chunk_rows']);obj.output_dtype=dtype
    if obj.chunk_rows<=0: raise ValueError('invalid chunk rows')
    obj.register_buffer('packed_codes',p.to(device));obj.register_buffer('s0',s.to(device));obj.register_buffer('signs',sign.to(device));obj.log_mult=nn.Parameter(mult.to(device))
    return obj

def _save_atomic(obj,path):
    import os
    import uuid
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    if path.exists(): raise FileExistsError(str(path))
    try:
        with temp.open('xb') as f: torch.save(obj,f);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists(): temp.unlink()

def _backbone(model):
    base=model.base
    if base.model.embed_tokens.weight is not base.lm_head.weight: raise ValueError('HF17 embedding/head must be tied')
    return base.model

def calibrate(model,calib_iter_factory,run_dir,layer_limit=None,identity=None,linear_backend='reference'):
    """교사 임베딩/head를 먼저 보정하고 각 decoder 그룹을 순차 보정한다."""
    from pathlib import Path
    if not callable(calib_iter_factory): raise TypeError('calibration must be a re-iterable factory')
    directory=Path(run_dir);directory.mkdir(parents=True,exist_ok=True)
    backbone=_backbone(model);device=next(model.parameters()).device
    if layer_limit is not None and (type(layer_limit) is not int or not 1<=layer_limit<=len(backbone.layers)): raise ValueError('invalid layer limit')
    limit=len(backbone.layers) if layer_limit is None else layer_limit
    if linear_backend not in ('reference','hip'): raise ValueError('unknown packed linear backend')
    existing=_prepare_run(directory,identity,limit,linear_backend) if identity is not None else 0
    if identity is None and any(directory.iterdir()): raise ValueError('resume requires identity')
    for p in model.parameters(): p.requires_grad_(False)
    if (directory/'tied.pt').exists():
        t=torch.load(directory/'tied.pt',map_location='cpu',weights_only=True);packed=_restore(t['packed'],device)
        if tuple(backbone.embed_tokens.weight.shape)!=(packed.rows,packed.width): raise ValueError('embedding dimensions differ')
        embed_scale=float(t['embed_scale'])
    else:
        head_h=None;count=0
        token_counts=torch.zeros(backbone.embed_tokens.weight.shape[0],dtype=torch.int64,device=device)
        with torch.no_grad():
            for batch in calib_iter_factory():
                if isinstance(batch,torch.Tensor): batch={'input_ids':batch}
                if not isinstance(batch,dict) or 'input_ids' not in batch: raise ValueError('calibration batches require input_ids')
                batch={k:v.to(device) for k,v in batch.items() if k in ('input_ids','attention_mask')}
                ids=batch['input_ids'].reshape(-1)
                hidden=backbone(**batch,use_cache=False).last_hidden_state.float().reshape(-1,backbone.config.hidden_size)
                if 'attention_mask' in batch:
                    mask=batch['attention_mask'].reshape(-1).bool()
                    ids=ids[mask];hidden=hidden[mask]
                if not hidden.numel():continue
                token_counts+=torch.bincount(ids,minlength=token_counts.numel())
                h=hidden.T@hidden
                head_h=h if head_h is None else head_h+h
                count+=len(hidden)
        if not count or head_h.trace()<=0: raise ValueError('invalid tied objective')
        embed=backbone.embed_tokens;old=embed.weight
        print('GPTQ tied embedding and output head',flush=True)
        packed=_make_tied_quant(old,head_h,token_counts,123456,
                               progress=lambda done,total: print(f'GPTQ tied rows {done}/{total}',flush=True))
        embed_scale=_effective_embed_scale(embed,old.dtype)
        _save_atomic({'packed':_snapshot(packed),'embed_scale':embed_scale},directory/'tied.pt')
    packed.linear_backend=linear_backend
    backbone.embed_tokens=TiedEmbedding(packed,embed_scale);model.base.lm_head=TiedHead(packed)
    for i,layer in enumerate(backbone.layers[:limit]):
        if i<existing:
            records=torch.load(directory/f'layer-{i:03d}.pt',map_location='cpu',weights_only=True)
            expected={p for group in _targets(layer) for p in group}
            if set(records)!=expected: raise ValueError('invalid projection inventory')
            for path,state in records.items():
                old=_module(layer,path);packed=_restore(state,device)
                if tuple(old.weight.shape)!=(packed.rows,packed.width): raise ValueError('projection dimensions differ')
                packed.linear_backend=linear_backend;_replace(layer,path,TernaryLinear(packed))
            continue
        print(f"GPTQ layer {i+1}/{limit}",flush=True)
        records={}
        for group_index,paths in enumerate(_targets(layer)):
            if not paths: continue
            hs=_capture(model,layer,paths,calib_iter_factory,device)
            for j,path in enumerate(paths):
                old=_module(layer,path)
                if not isinstance(old,nn.Linear) or old.bias is not None: raise ValueError('unsupported projection '+path)
                packed=_make_quant(old.weight,hs[path],i*100+group_index*10+j)
                records[path]=_snapshot(packed);packed.linear_backend=linear_backend;_replace(layer,path,TernaryLinear(packed))
        _save_atomic(records,directory/f'layer-{i:03d}.pt')
    manifest=directory/'manifest.pt'
    expected={'format':GPTQ_FORMAT,'model_layers':len(backbone.layers),'quantized_layers':limit,'linear_backend':linear_backend}
    if manifest.exists():
        if torch.load(manifest,map_location='cpu',weights_only=True)!=expected: raise ValueError('invalid quant manifest')
    else: _save_atomic(expected,manifest)
    return model

def load_quantized(model,run_dir,*,allow_legacy=False,linear_backend=None):
    from pathlib import Path
    d=Path(run_dir);backbone=_backbone(model);device=next(model.parameters()).device
    manifest=torch.load(d/'manifest.pt',map_location='cpu',weights_only=True)
    format_=manifest.get('format')
    if format_ not in (SUPPORTED_GPTQ_FORMATS+(LEGACY_FORMAT,) if allow_legacy else SUPPORTED_GPTQ_FORMATS) or manifest.get('model_layers')!=len(backbone.layers): raise ValueError('invalid quant manifest')
    backend=linear_backend or manifest.get('linear_backend','reference')
    if backend not in ('reference','hip'): raise ValueError('unknown packed linear backend')
    limit=manifest.get('quantized_layers')
    if type(limit) is not int or not 1<=limit<=len(backbone.layers): raise ValueError('invalid quantized layer count')
    for p in model.parameters():p.requires_grad_(False)
    for i,layer in enumerate(backbone.layers[:limit]):
        records=torch.load(d/f'layer-{i:03d}.pt',map_location='cpu',weights_only=True)
        expected={p for group in _targets(layer) for p in group}
        if set(records)!=expected: raise ValueError('invalid projection inventory')
        for path,state in records.items():
            old=_module(layer,path);packed=_restore(state,device)
            if tuple(old.weight.shape)!=(packed.rows,packed.width): raise ValueError('projection dimensions differ')
            packed.linear_backend=backend;_replace(layer,path,TernaryLinear(packed))
    t=torch.load(d/'tied.pt',map_location='cpu',weights_only=True);packed=_restore(t['packed'],device)
    if tuple(backbone.embed_tokens.weight.shape)!=(packed.rows,packed.width): raise ValueError('embedding dimensions differ')
    packed.linear_backend=backend
    backbone.embed_tokens=TiedEmbedding(packed,float(t['embed_scale']));model.base.lm_head=TiedHead(packed)
    return model

def _prepare_run(directory,identity,limit,linear_backend='reference'):
    if not isinstance(identity,str) or not identity.strip(): raise ValueError('resume requires a nonempty run identity')
    path=directory/'identity.pt'; expected={'identity':identity,'quantized_layers':limit,'format':GPTQ_FORMAT,'linear_backend':linear_backend}
    if path.exists():
        if torch.load(path,map_location='cpu',weights_only=True)!=expected: raise ValueError('run identity mismatch')
    else:
        import re
        def orphan(p):
            return p.is_file() and bool(re.fullmatch(r'(?:identity\.pt|layer-\d{3}\.pt|tied\.pt|manifest\.pt)\.[0-9a-f]{32}\.tmp',p.name))
        if any(not orphan(p) for p in directory.iterdir()): raise ValueError('nonempty run without identity')
        _save_atomic(expected,path)
    files=list(directory.glob('layer-*.pt'))
    names={f'layer-{i:03d}.pt' for i in range(len(files))}
    if {p.name for p in files}!=names or len(files)>limit: raise ValueError('noncontiguous or unexpected layer artifacts')
    if files and not (directory/'tied.pt').exists(): raise ValueError('layer artifacts before tied embedding')
    if (directory/'manifest.pt').exists() and (len(files)!=limit or not (directory/'tied.pt').exists()): raise ValueError('incomplete quant manifest')
    return len(files)

class TernaryFinalNorm(nn.Module):
    """Gemma4 RMS norm with directly quantized gain; no rotation is applied to gain."""
    def __init__(self,codes,scales,eps):
        super().__init__()
        if codes.ndim!=1 or codes.numel()%64 or scales.shape!=(codes.numel()//64,): raise ValueError('invalid norm shape')
        self.width=codes.numel();self.eps=float(eps);self.with_scale=True
        self.register_buffer('packed_codes',_pack(codes.reshape(1,-1)).reshape(-1))
        self.register_buffer('s0',scales.detach().float())
        self.log_mult=nn.Parameter(torch.zeros_like(self.s0))
    def forward(self,x):
        p=self.packed_codes
        v=torch.stack(tuple((p>>shift)&3 for shift in (0,2,4,6)),dim=-1).reshape(-1)
        v=torch.where(v==2,-torch.ones_like(v,dtype=torch.int8),v.to(torch.int8))
        gain=v.float()*(self.s0*self.log_mult.exp()).repeat_interleave(64)
        f=x.float();norm=f*torch.pow(f.square().mean(-1,keepdim=True)+self.eps,-0.5)
        return (norm*gain).to(x.dtype)

def quantize_final_norm(model):
    norm=model.base.model.norm
    if isinstance(norm,TernaryFinalNorm): raise ValueError('final norm already quantized')
    if getattr(norm,'with_scale',None) is not True or not hasattr(norm,'weight') or not hasattr(norm,'eps'): raise ValueError('unsupported final norm')
    weight=norm.weight.detach().float()
    if weight.ndim!=1 or weight.numel()%64 or not bool(torch.isfinite(weight).all()): raise ValueError('invalid final norm weight')
    groups=weight.reshape(-1,64);absolute=groups.abs();mean=absolute.mean(1,keepdim=True)
    best=torch.full_like(mean,float('inf'));scale=torch.zeros_like(mean);threshold=torch.zeros_like(mean)
    for ratio in (0.3+0.05*i for i in range(19)):
        mask=absolute>mean*ratio;candidate=(absolute*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
        err=(absolute-candidate*mask).square().sum(1,keepdim=True);choose=err<best
        best=torch.where(choose,err,best);scale=torch.where(choose,candidate,scale);threshold=torch.where(choose,mean*ratio,threshold)
    codes=(groups.sign()*(absolute>threshold)).to(torch.int8).reshape(-1)
    model.base.model.norm=TernaryFinalNorm(codes,scale.reshape(-1),norm.eps)
    return model.base.model.norm

def quantized_inventory(model):
    """Named objects for caller-owned export; shared tied object appears exactly once."""
    return [(name,module) for name,module in model.named_modules() if isinstance(module,(PackedTernary,TernaryFinalNorm))]

@torch.no_grad()
def _gptq_inverse(hessian,damp):
    h=hessian.float().clone()
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or damp<=0 or not bool(torch.isfinite(h).all()) or not bool((h.diag()>0).any()): raise ValueError('invalid calibration Hessian')
    dead=h.diag()==0;h[dead,dead]=1
    h+=damp*h.diag().mean()*torch.eye(h.shape[0],device=h.device)
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True),dead

@torch.no_grad()
def _gptq_with_inverse(weight,inverse,dead,group):
    w=weight.float().clone();w[:,dead]=0
    codes=torch.zeros_like(w,dtype=torch.int8);scales=torch.zeros(w.shape[0],w.shape[1]//group,device=w.device)
    for start in range(0,w.shape[1],group):
        end=start+group;part=w[:,start:end].clone()
        ordered=part.abs().sort(dim=1,descending=True).values
        sums=ordered.cumsum(dim=1)
        counts=torch.arange(1,group+1,dtype=part.dtype,device=part.device)
        best=(sums.square()/counts).argmax(dim=1,keepdim=True)
        alpha=sums.gather(1,best)/(best+1)
        errors=torch.zeros_like(part);local=inverse[start:end,start:end]
        for j in range(group):
            column=part[:,j];code=column.sign()*((column.abs()>alpha[:,0]/2)&(alpha[:,0]>0));codes[:,start+j]=code.to(torch.int8)
            error=(column-code*alpha[:,0])/local[j,j];part[:,j:]-=error[:,None]*local[j,j:][None,:];errors[:,j]=error
        scales[:,start//group]=alpha[:,0];w[:,end:]-=errors@inverse[start:end,end:]
    return codes,scales


def _effective_embed_scale(embed,dtype):
    value=getattr(embed,'embed_scale',None)
    if not isinstance(value,torch.Tensor) or value.numel()!=1: raise ValueError('missing embedding scale buffer')
    scale=float(value.to(dtype=dtype))
    if not math.isfinite(scale) or scale<=0: raise ValueError('invalid embedding scale')
    return scale
