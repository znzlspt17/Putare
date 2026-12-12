"""Quality-gated, byte-preserving Putare full-ternary GGUF extension exporter."""
import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

# Existing GGUF v3 parser is part of the Putare repository.
try:
    from moe_prune.gguf import GGUF
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from moe_prune.gguf import GGUF

CHUNK=1024*1024
BAD_CODES=bytes(int(any((v>>s)&3==3 for s in (0,2,4,6))) for v in range(256))
TARGET=re.compile(r'base\.model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj)|router\.proj)\.weight')

def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(CHUNK),b''):h.update(b)
    return h.hexdigest()

def _string(s):
    b=s.encode('utf-8');return struct.pack('<Q',len(b))+b

def _meta(k,v):return _string(k)+struct.pack('<I',8)+_string(v)

def _safetensor_index(path):
    size=path.stat().st_size
    with path.open('rb') as f:
        raw=f.read(8)
        if len(raw)!=8:raise ValueError('truncated safetensors')
        length=struct.unpack('<Q',raw)[0]
        if length>100_000_000 or length>size-8:raise ValueError('invalid safetensors header')
        header=json.loads(f.read(length))
    base=8+length;records={};ranges=[]
    for name,v in header.items():
        if name=='__metadata__':continue
        shape=v['shape'];dtype=v['dtype'];offsets=v['data_offsets'];unit={'U8':1,'I8':1,'F32':4}.get(dtype)
        if not unit or not isinstance(shape,list) or not 1<=len(shape)<=4 or any(type(x) is not int or x<=0 for x in shape) or not isinstance(offsets,list) or len(offsets)!=2:raise ValueError('invalid safetensor schema')
        a,b=offsets
        if type(a) is not int or type(b) is not int or a<0 or b-a!=math.prod(shape)*unit or base+b>size:raise ValueError('invalid safetensor range')
        ranges.append((a,b));records[name]={'path':path,'start':base+a,'size':b-a,'shape':shape,'dtype':dtype}
    end=0
    for a,b in sorted(ranges):
        if a!=end:raise ValueError('overlapping or noncontiguous safetensors')
        end=b
    if base+end!=size:raise ValueError('invalid safetensors trailing data')
    return header.get('__metadata__',{}),records

def _transfer(t,out=None,validate=None):
    h=hashlib.sha256();remaining=t['size']
    with t['path'].open('rb') as f:
        f.seek(t['start'])
        while remaining:
            b=f.read(min(CHUNK,remaining))
            if not b:raise ValueError('truncated tensor data')
            if validate=='codes' and b'\1' in b.translate(BAD_CODES):raise ValueError('reserved ternary code')
            if validate=='signs' and any(v not in (1,255) for v in b):raise ValueError('invalid signs')
            if validate=='scales':
                vals=array.array('f');vals.frombytes(b)
                if sys.byteorder!='little':vals.byteswap()
                if any(not math.isfinite(x) or x<0 for x in vals):raise ValueError('invalid scale')
            h.update(b)
            if out is not None:out.write(b)
            remaining-=len(b)
    return h.hexdigest()

def export_gguf(source,selection_dir,destination,source_sha256,*,_candidate_metadata=None):
    source=Path(source);directory=Path(selection_dir);destination=Path(destination)
    if destination.exists() or destination.resolve()==source.resolve():raise FileExistsError('output already exists or equals source')
    if not isinstance(source_sha256,str) or not re.fullmatch('[0-9a-f]{64}',source_sha256):raise ValueError('source SHA-256 is required')
    choice=json.loads((directory/'selection.json').read_text(encoding='utf-8-sig'))
    variant=choice.get('selected');primary=choice.get('primary',{});norm=choice.get('final_norm',{})
    candidate=(_candidate_metadata is not None)
    if candidate:
        if _candidate_metadata.get('quality')=='unvalidated':
            if variant!='main' or choice.get('status')!='unvalidated':raise ValueError('invalid unvalidated candidate')
        elif _candidate_metadata.get('quality')=='passed':
            if variant not in ('main','with-final-norm') or primary.get('passed') is not True or norm.get('passed')!=(variant=='with-final-norm'):raise ValueError('invalid verified candidate selection')
        else:raise ValueError('invalid candidate quality')
    elif variant not in ('main','with-final-norm') or primary.get('passed') is not True or type(norm.get('passed')) is not bool or norm['passed']!=(variant=='with-final-norm'):raise ValueError('quality selection did not pass or is inconsistent')
    manifest=json.loads((directory/(variant+'-manifest.json')).read_text(encoding='utf-8-sig'))
    data=directory/(variant+'-fp32-scales.safetensors')
    identity=choice.get('best_scales_sha256')
    if not isinstance(identity,str) or not identity or manifest.get('variant')!=variant or manifest.get('identity')!=identity or manifest.get('digest')!=_sha(data):raise ValueError('candidate provenance mismatch')
    smeta,st=_safetensor_index(data)
    if smeta.get('identity')!=identity or smeta.get('variant')!=variant:raise ValueError('safetensors provenance mismatch')
    if _sha(source)!=source_sha256:raise ValueError('source SHA-256 mismatch')
    original=GGUF(source);meta=original.metadata
    if meta.get('general.architecture')!='putare_ternary_gemma4' or meta.get('putare_ternary.version')!='1' or any(k.startswith('putare_full_ternary.') for k in meta):raise ValueError('unsupported source GGUF')
    source_meta=json.loads(meta['putare_ternary.tensors']);assets=json.loads(meta['putare_ternary.assets']);json.loads(assets['config.json'])
    original_map={t.name:t for t in original.tensors}
    if set(original_map)!=set(source_meta):raise ValueError('source tensor inventory mismatch')
    expected={name for name in original_map if TARGET.fullmatch(name)}|{'base.model.embed_tokens.weight'}
    if variant=='with-final-norm':expected.add('base.model.norm.weight')
    inventory=manifest.get('tensors')
    if not isinstance(inventory,dict) or not inventory:raise ValueError('empty candidate inventory')
    mapped={}
    for name,entry in inventory.items():
        if name=='base.model.norm':target='base.model.norm.weight'
        elif name.endswith('.packed'):target=name[:-7]+'.weight'
        else:raise ValueError('unsupported candidate name')
        if target in mapped:raise ValueError('duplicate target')
        mapped[target]=(name,entry)
    if set(mapped)!=expected:raise ValueError('candidate tensor inventory does not match source projections')
    if any(name not in original_map for name in expected):raise ValueError('missing target weight')
    records=[];outmeta={};used=set();ext={}
    for target,(prefix,entry) in mapped.items():
        original_tensor=original_map[target];shape=list(reversed(original_tensor.shape))
        is_norm=target=='base.model.norm.weight'
        if original_tensor.kind!=30 or source_meta[target]['dtype']!='BF16' or (len(shape)!=1 if is_norm else len(shape)!=2):raise ValueError('invalid source target shape or type')
        rows,width=(1,shape[0]) if is_norm else shape
        if width%64 or entry.get('rows')!=rows or entry.get('width')!=width or entry.get('group')!=64 or entry.get('scale_dtype')!='float32' or entry.get('code_packing')!='openbonsai_2bit_v1' or entry.get('rotation')!=('none' if is_norm else 'signed_hadamard64'):raise ValueError('candidate tensor contract mismatch')
        if is_norm and (type(entry.get('eps')) not in (float,int) or not math.isfinite(entry['eps']) or entry['eps']<=0):raise ValueError('invalid norm epsilon')
        if target=='base.model.embed_tokens.weight' and (type(entry.get('embedding_scale')) not in (float,int) or not math.isfinite(entry['embedding_scale']) or entry['embedding_scale']<=0):raise ValueError('missing or invalid tied embedding scale')
        fields={'codes':('U8',[width//4] if is_norm else [rows,width//4]),'scales':('F32',[width//64] if is_norm else [rows,width//64])}
        if not is_norm:fields['signs']=('I8',[width])
        field_names={}
        for suffix,(dtype,dims) in fields.items():
            key=prefix+'.'+suffix;t=st.get(key)
            if t is None or t['dtype']!=dtype or t['shape']!=dims:raise ValueError('candidate tensor shape/dtype mismatch')
            used.add(key);outname=target+'.ternary.'+suffix
            t=dict(t,name=outname,kind={'U8':24,'I8':24,'F32':0}[dtype]);t['sha256']=_transfer(t,validate=suffix)
            records.append(t);outmeta[outname]={'dtype':dtype,'sha256':t['sha256']};field_names[suffix]=outname
        ext[target]={'rows':rows,'width':width,'group':64,'rotation':entry['rotation'],'fields':field_names,**({'eps':entry['eps']} if is_norm else {}),**({'embedding_scale':entry['embedding_scale']} if target=='base.model.embed_tokens.weight' else {})}
    if set(st)!=used:raise ValueError('unexpected candidate tensor')
    for name,t in original_map.items():
        item=source_meta[name];dtype=item.get('dtype');kind={'F32':0,'F16':1,'I8':24,'U8':24,'BF16':30}.get(dtype)
        if kind!=t.kind:raise ValueError('invalid source tensor dtype')
        record={'name':name,'path':source,'start':original.data_offset+t.offset,'size':t.nbytes,'shape':list(reversed(t.shape)),'kind':t.kind,'dtype':dtype,'sha256':item['sha256']}
        if not re.fullmatch('[0-9a-f]{64}',record['sha256']):raise ValueError('invalid source hash')
        if name in mapped:
            if _transfer(record)!=record['sha256']:raise ValueError('source tensor hash mismatch')
        else:records.append(record);outmeta[name]=item
    extension={'format':'putare_full_ternary_v1','source_sha256':source_sha256,'variant':variant,'identity':identity,'candidate_sha256':manifest['digest'],'codes':{'0':'zero','1':'positive','2':'negative','3':'reserved'},'packing':'four 2-bit codes per byte, low bits first','tensors':ext}
    if candidate: extension.update(_candidate_metadata)
    metadata=[raw for key,_,raw in original.metadata_raw if key!='putare_ternary.tensors']
    metadata.extend([_meta('putare_ternary.tensors',json.dumps(outmeta,sort_keys=True)),_meta('putare_full_ternary.version','1'),_meta('putare_full_ternary.inventory',json.dumps(extension,sort_keys=True))])
    header=bytearray(b'GGUF'+struct.pack('<IQQ',3,len(records),len(metadata)))
    for m in metadata:header+=m
    offset=0
    for t in records:
        offset+=-offset%original.alignment;t['offset']=offset
        header+=_string(t['name'])+struct.pack('<I',len(t['shape']))+struct.pack('<'+'Q'*len(t['shape']),*reversed(t['shape']))+struct.pack('<IQ',t['kind'],offset)
        offset+=t['size']
    created=False
    try:
        with destination.open('xb') as out:
            created=True;out.write(header);out.write(bytes(-out.tell()%original.alignment));base=out.tell()
            for t in records:
                out.write(bytes(base+t['offset']-out.tell()))
                if _transfer(t,out)!=t['sha256']:raise ValueError('tensor changed during writing or hash mismatch')
            out.flush();os.fsync(out.fileno())
        written=GGUF(destination)
        if len(written.tensors)!=len(records):raise ValueError('output inventory mismatch')
        for t in written.tensors:
            if _transfer({'path':destination,'start':written.data_offset+t.offset,'size':t.nbytes})!=outmeta[t.name]['sha256']:raise ValueError('output tensor hash mismatch')
        result={'source_sha256':source_sha256,'output_sha256':_sha(destination),'variant':variant,'tensors':len(records)}
        if candidate:result['quality']=_candidate_metadata['quality']
        return result
    except BaseException:
        if created:destination.unlink(missing_ok=True)
        raise

def export_v2_candidate(source,gptq_dir,checkpoint,source_manifest,destination,*,_release=None):
    """실제 v2 GPTQ와 Dust 체크포인트를 미검증 후보로 패킹해 내보낸다."""
    import torch
    from safetensors.torch import save_file

    if __package__:
        from .gptq_format import SUPPORTED_GPTQ_FORMATS
    else:
        from gptq_format import SUPPORTED_GPTQ_FORMATS

    source=Path(source);gptq=Path(gptq_dir);checkpoint=Path(checkpoint)
    source_manifest=Path(source_manifest);destination=Path(destination)
    if destination.exists() or destination.resolve()==source.resolve():raise FileExistsError('output already exists or equals source')
    if checkpoint.parent.resolve()!=gptq.parent.resolve():raise ValueError('Dust and GPTQ must belong to same run')
    teacher_manifest=json.loads(source_manifest.read_text(encoding='utf-8-sig'))
    source_sha256=teacher_manifest.get('gguf_sha256')
    teacher_sha256=teacher_manifest.get('source_sha256',{}).get('model.safetensors')
    if not isinstance(source_sha256,str) or not re.fullmatch('[0-9a-f]{64}',source_sha256) or not isinstance(teacher_sha256,str) or not re.fullmatch('[0-9a-f]{64}',teacher_sha256):raise ValueError('invalid source manifest')
    if _sha(source)!=source_sha256:raise ValueError('source SHA-256 mismatch')
    identity=json.loads((gptq.parent/'run-identity.json').read_text(encoding='utf-8'))
    if identity.get('method')!='dust' or identity.get('teacher',{}).get('model.safetensors')!=teacher_sha256:raise ValueError('teacher identity mismatch')
    manifest=torch.load(gptq/'manifest.pt',map_location='cpu',weights_only=True)
    model_layers=manifest.get('model_layers')
    if (manifest.get('format') not in SUPPORTED_GPTQ_FORMATS
            or type(model_layers) is not int or model_layers<1
            or manifest.get('quantized_layers')!=model_layers
            or manifest.get('linear_backend') not in ('reference','hip')):raise ValueError('complete tied GPTQ manifest required')
    if identity.get('gptq_format')!=manifest['format'] or identity.get('linear_backend')!=manifest['linear_backend']:raise ValueError('GPTQ run identity mismatch')
    if {p.name for p in gptq.glob('layer-*.pt')}!={f'layer-{i:03d}.pt' for i in range(model_layers)}:raise ValueError('GPTQ layer inventory mismatch')
    sig=lambda value:hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
    calibration=[row for line in (gptq.parent/'calibration.jsonl').read_text(encoding='utf-8').splitlines()
                 if (row:=json.loads(line)).get('usable') is True]
    trace=json.loads((gptq.parent/'trace-digests.json').read_text(encoding='utf-8'))
    gptq_identity=torch.load(gptq/'identity.pt',map_location='cpu',weights_only=True)
    expected_identity={'identity':sig({'run':sig(identity),'calibration':calibration}),
                       'quantized_layers':model_layers,'format':manifest['format'],
                       'linear_backend':manifest['linear_backend']}
    if not calibration or trace.get('calibration')!=sig(calibration) or gptq_identity!=expected_identity:raise ValueError('GPTQ lineage mismatch')
    artifact_names=['identity.pt','manifest.pt','tied.pt']+[f'layer-{i:03d}.pt' for i in range(model_layers)]
    artifact_hashes={name:_sha(gptq/name) for name in artifact_names}
    checkpoint_hash=_sha(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    scales=saved.get('scales')
    step=saved.get('step',saved.get('done'))
    if saved.get('method')!='dust' or type(step) is not int or step<1 or not isinstance(scales,dict) or not scales:raise ValueError('invalid Dust checkpoint')
    if not isinstance(identity.get('dust_recipe'),dict) or saved.get('recipe')!=identity['dust_recipe']:raise ValueError('Dust recipe mismatch')
    phase=json.loads((gptq.parent/'phase-metrics'/'dust.json').read_text(encoding='utf-8'))
    before=json.loads((gptq.parent/'expert-before.json').read_text(encoding='utf-8'))
    after=json.loads((gptq.parent/'expert-after.json').read_text(encoding='utf-8'))
    if phase.get('status')!='complete' or before!=after or not re.fullmatch('[0-9a-f]{64}',str(before.get('sha256'))) or not before.get('tensors'):raise ValueError('Dust completion or expert integrity mismatch')
    if checkpoint.name=='dust-distill.pt':
        if identity.get('mode')!='pilot' or saved.get('done')!=1 or saved.get('items')!=1:raise ValueError('pilot Dust checkpoint mismatch')
    else:
        state=torch.load(gptq.parent/'dust-distill.pt',map_location='cpu',weights_only=True)
        if (identity.get('mode')!='full' or checkpoint.name!=f'best-dust-scales-{step:03d}.pt'
                or state.get('method')!='dust' or state.get('recipe')!=identity['dust_recipe']
                or state.get('best_step')!=step or type(state.get('done')) is not int or state['done']<step):raise ValueError('selected Dust checkpoint mismatch')
    tensors={};inventory={};consumed=set()

    def add(prefix,packed,embedding_scale=None):
        rows,width=packed.get('rows'),packed.get('width')
        if type(rows) is not int or rows<1 or type(width) is not int or width<1 or width%64:raise ValueError('invalid packed shape')
        codes=packed.get('packed_codes');base=packed.get('s0');signs=packed.get('signs')
        key=prefix+'.log_mult';mult=scales.get(key)
        if (not isinstance(codes,torch.Tensor) or codes.dtype!=torch.uint8 or tuple(codes.shape)!=(rows,width//4)
                or not isinstance(base,torch.Tensor) or base.dtype!=torch.float32 or tuple(base.shape)!=(rows,width//64)
                or not isinstance(signs,torch.Tensor) or signs.dtype!=torch.int8 or tuple(signs.shape)!=(width,)
                or not isinstance(mult,torch.Tensor) or mult.dtype!=torch.float32 or mult.shape!=base.shape):raise ValueError('invalid packed tensor or Dust scale')
        if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(mult).all()):raise ValueError('nonfinite Dust scale')
        effective=base*mult.exp()
        if not bool(torch.isfinite(effective).all()) or bool((effective<0).any()):raise ValueError('invalid effective scale')
        tensors[prefix+'.codes']=codes.contiguous();tensors[prefix+'.scales']=effective.contiguous();tensors[prefix+'.signs']=signs.contiguous()
        entry={'width':width,'rows':rows,'group':64,'scale_dtype':'float32',
               'code_packing':'openbonsai_2bit_v1','rotation':'signed_hadamard64'}
        if embedding_scale is not None:
            if type(embedding_scale) not in (float,int) or not math.isfinite(embedding_scale) or embedding_scale<=0:raise ValueError('invalid embedding scale')
            entry['embedding_scale']=float(embedding_scale)
        inventory[prefix]=entry;consumed.add(key)

    tied=torch.load(gptq/'tied.pt',map_location='cpu',weights_only=True)
    add('base.model.embed_tokens.packed',tied['packed'],tied.get('embed_scale'))
    for i in range(model_layers):
        layer=torch.load(gptq/f'layer-{i:03d}.pt',map_location='cpu',weights_only=True)
        if not isinstance(layer,dict) or not layer:raise ValueError('invalid GPTQ layer')
        for path,packed in layer.items():
            if not isinstance(path,str) or not re.fullmatch(r'(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj)|router\.proj)',path):raise ValueError('unexpected GPTQ projection')
            add(f'base.model.layers.{i}.{path}.packed',packed)
    if set(scales)!=consumed:raise ValueError('Dust scale inventory mismatch')
    if checkpoint_hash!=_sha(checkpoint) or artifact_hashes!={name:_sha(gptq/name) for name in artifact_names}:raise ValueError('checkpoint changed during export preparation')
    selected='main'
    if _release is not None:
        proof=_release['proof'];sources=proof.get('sources',{})
        if (sources.get('scales')!=checkpoint_hash or sources.get('gptq')!=artifact_hashes
                or sources.get('teacher',{}).get('model.safetensors')!=teacher_sha256):
            raise ValueError('quality proof model identity mismatch')
        selected=_release['selected']
        if selected=='with-final-norm':
            try:
                from experiments.full_ternary_g4 import evaluation205
            except ModuleNotFoundError:
                import evaluation205
            artifact=evaluation205.validate_norm_artifact(_release['norm_path'],proof)
            if artifact['digest']!=_release['norm_sha256']:raise ValueError('final norm proof mismatch')
            norm=artifact['state'];width=artifact['width'];eps=artifact['eps']
            norm_scales=norm['s0']*norm['log_mult'].exp()
            if not bool(torch.isfinite(norm_scales).all()):raise ValueError('invalid final norm scale')
            tensors['base.model.norm.codes']=norm['packed_codes'].contiguous()
            tensors['base.model.norm.scales']=norm_scales.contiguous()
            inventory['base.model.norm']={'width':width,'rows':1,'group':64,'scale_dtype':'float32',
                'code_packing':'openbonsai_2bit_v1','rotation':'none','eps':eps}
        elif selected!='main':raise ValueError('invalid selected quality variant')
    metadata={'quality':'passed' if _release is not None else 'unvalidated','gptq_format':manifest['format'],'linear_backend':manifest['linear_backend'],
              'teacher_model_sha256':teacher_sha256,'dust_checkpoint_sha256':checkpoint_hash,
              'source_manifest_sha256':_sha(source_manifest),'scale_materialization':'cpu_float32_exp',
              'run_identity_sha256':_sha(gptq.parent/'run-identity.json'),'expert_identity':before,'dust_step':step,
              'gptq_artifacts':artifact_hashes}
    if _release is not None:
        metadata['primary_proof']=_release['proof']
        metadata['final_norm_report']=_release.get('norm_report')
    with tempfile.TemporaryDirectory(prefix='putare18-export-') as temp:
        stage=Path(temp);data=stage/(selected+'-fp32-scales.safetensors')
        save_file(tensors,str(data),metadata={'identity':checkpoint_hash,'variant':selected})
        (stage/(selected+'-manifest.json')).write_text(json.dumps({'variant':selected,'identity':checkpoint_hash,
             'digest':_sha(data),'tensors':inventory}),encoding='utf-8')
        choice={'selected':selected,'best_scales_sha256':checkpoint_hash}
        if _release is None:choice['status']='unvalidated'
        else:choice.update({'primary':{'passed':True},'final_norm':{'passed':selected=='with-final-norm'}})
        (stage/'selection.json').write_text(json.dumps(choice),encoding='utf-8')
        return export_gguf(source,stage,destination,source_sha256,_candidate_metadata=metadata)


def export_v2_quality_gated(source,gptq_dir,checkpoint,source_manifest,destination,*,engine,
                            teacher_dir,snapshot,primary_dirs,norm_dirs=None,norm_path=None):
    """205개 답안과 채점 근거를 다시 확인한 뒤 출시용 GGUF와 매니페스트를 만든다."""
    try:
        from experiments.full_ternary_g4 import evaluation205
    except ModuleNotFoundError:
        import evaluation205
    destination=Path(destination)
    sidecar=destination.with_name(destination.name+'.manifest.json')
    if destination.exists() or sidecar.exists():raise FileExistsError('GGUF or manifest already exists')
    if (norm_dirs is None)!=(norm_path is None):raise ValueError('norm reports and artifact must be provided together')
    if norm_dirs is None:
        proof,reports=evaluation205.verified_primary(engine,primary_dirs,snapshot,teacher_dir,gptq_dir,checkpoint)
        release={'proof':proof,'selected':'main','primary_report':reports}
    else:
        result=evaluation205.verified_norm_reports(engine,primary_dirs,norm_dirs,snapshot,teacher_dir,gptq_dir,checkpoint,norm_path)
        release={'proof':result['primary_proof'],'selected':result['selected'],'primary_report':result['primary'],
                 'norm_report':result['final_norm'],'norm_path':str(norm_path),'norm_sha256':result['norm_sha256']}
    output=export_v2_candidate(source,gptq_dir,checkpoint,source_manifest,destination,_release=release)
    sidecar_created=False
    try:
        if output['quality']!='passed' or output['variant']!=release['selected'] or _sha(destination)!=output['output_sha256']:
            raise ValueError('quality-gated GGUF verification mismatch')
        document={'gguf_sha256':output['output_sha256'],'quality':'passed','variant':output['variant'],
                  'primary_proof':release['proof'],'primary_report':release['primary_report'],
                  'final_norm_report':release.get('norm_report'),'final_norm_sha256':release.get('norm_sha256')}
        with sidecar.open('x',encoding='utf-8') as stream:
            sidecar_created=True
            json.dump(document,stream,ensure_ascii=False,indent=2)
            stream.flush();os.fsync(stream.fileno())
    except BaseException:
        destination.unlink(missing_ok=True)
        if sidecar_created:sidecar.unlink(missing_ok=True)
        raise
    return {**output,'manifest':str(sidecar)}


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('selection_dir');p.add_argument('destination');p.add_argument('--source-sha256');p.add_argument('--v2-checkpoint');p.add_argument('--source-manifest')
    p.add_argument('--quality-gated',action='store_true');p.add_argument('--teacher-dir');p.add_argument('--snapshot')
    p.add_argument('--primary-aime');p.add_argument('--primary-lcb');p.add_argument('--norm-aime');p.add_argument('--norm-lcb');p.add_argument('--norm-artifact')
    a=p.parse_args()
    if a.quality_gated:
        if not all((a.v2_checkpoint,a.source_manifest,a.teacher_dir,a.snapshot,a.primary_aime,a.primary_lcb)):
            p.error('--quality-gated requires v2 checkpoint, source manifest, teacher, snapshot and both primary reports')
        if any((a.norm_aime,a.norm_lcb,a.norm_artifact)) and not all((a.norm_aime,a.norm_lcb,a.norm_artifact)):
            p.error('all three norm arguments are required')
        from tools import putare_lcb_torch as engine
        norms={'aime':a.norm_aime,'lcb':a.norm_lcb} if a.norm_artifact else None
        result=export_v2_quality_gated(a.source,a.selection_dir,a.v2_checkpoint,a.source_manifest,a.destination,
               engine=engine,teacher_dir=a.teacher_dir,snapshot=a.snapshot,
               primary_dirs={'aime':a.primary_aime,'lcb':a.primary_lcb},norm_dirs=norms,norm_path=a.norm_artifact)
    elif a.v2_checkpoint:
        if not a.source_manifest:p.error('--v2-checkpoint requires --source-manifest')
        result=export_v2_candidate(a.source,a.selection_dir,a.v2_checkpoint,a.source_manifest,a.destination)
    else:
        if not a.source_sha256:p.error('--source-sha256 is required for selected models')
        result=export_gguf(a.source,a.selection_dir,a.destination,a.source_sha256)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
