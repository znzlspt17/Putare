import pytest
import hashlib,json,struct,tempfile,unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from moe_prune.gguf import GGUF
from experiments.full_ternary_g4.export_gguf import export_gguf

def string(s):
    b=s.encode();return struct.pack('<Q',len(b))+b

def fixture(root):
    src=root/'original.gguf'; original={
      'base.model.layers.0.self_attn.q_proj.weight':(30,[2,64],bytes(256)),
      'base.model.embed_tokens.weight':(30,[4,64],bytes(512)),
      'base.model.layers.0.experts.experts.0.down.packed_codes':(24,[64],bytes([0x55])*64),
      'base.model.norm.weight':(30,[64],bytes(128)),
    }
    assets={'config.json':json.dumps({'text_config':{'num_hidden_layers':1}}),'tokenizer.json':'fixture','chat_template.jinja':'test'}
    itemmeta={n:{'dtype':'U8' if t==24 else 'BF16','sha256':hashlib.sha256(b).hexdigest()} for n,(t,_,b) in original.items()}
    meta={'general.architecture':'putare_ternary_gemma4','putare_ternary.version':'1','putare_ternary.assets':json.dumps(assets),'putare_ternary.tensors':json.dumps(itemmeta)}
    header=bytearray(b'GGUF'+struct.pack('<IQQ',3,len(original),len(meta)))
    for k,v in meta.items():header+=string(k)+struct.pack('<I',8)+string(v)
    off=0;entries=[]
    for name,(kind,shape,data) in original.items():
        off+=-off%32;entries.append((off,data));header+=string(name)+struct.pack('<I',len(shape))+struct.pack('<'+'Q'*len(shape),*reversed(shape))+struct.pack('<IQ',kind,off);off+=len(data)
    header+=bytes(-len(header)%32);base=len(header)
    for off,data in entries:header+=bytes(base+off-len(header))+data
    src.write_bytes(header)
    tensors={};inv={}
    for path,rows in [('base.model.layers.0.self_attn.q_proj.packed',2),('base.model.embed_tokens.packed',4)]:
        tensors[path+'.codes']=torch.zeros((rows,16),dtype=torch.uint8)
        tensors[path+'.scales']=torch.ones((rows,1),dtype=torch.float32)
        tensors[path+'.signs']=torch.ones(64,dtype=torch.int8)
        inv[path]={'width':64,'rows':rows,'group':64,'scale_dtype':'float32','code_packing':'openbonsai_2bit_v1','rotation':'signed_hadamard64'}
    inv['base.model.embed_tokens.packed']['embedding_scale']=8.0
    st=root/'main-fp32-scales.safetensors';save_file(tensors,str(st),metadata={'identity':'fixture','variant':'main'})
    (root/'main-manifest.json').write_text(json.dumps({'variant':'main','identity':'fixture','digest':hashlib.sha256(st.read_bytes()).hexdigest(),'tensors':inv}))
    (root/'selection.json').write_text(json.dumps({'selected':'main','primary':{'passed':True},'final_norm':{'passed':False},'best_scales_sha256':'fixture'}))
    return src,original

class ExportTests(unittest.TestCase):
 def test_selected_packed_tensors_preserve_other_data_and_metadata(self):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src,original=fixture(root);dst=root/'result.gguf'
        export_gguf(src,root,dst,hashlib.sha256(src.read_bytes()).hexdigest())
        g=GGUF(dst);names={t.name for t in g.tensors}
        self.assertNotIn('base.model.embed_tokens.weight',names)
        self.assertIn('base.model.embed_tokens.weight.ternary.codes',names)
        self.assertIn('base.model.layers.0.experts.experts.0.down.packed_codes',names)
        self.assertEqual(json.loads(g.metadata['putare_ternary.assets'])['tokenizer.json'],'fixture')
        norm=next(t for t in g.tensors if t.name=='base.model.norm.weight')
        with dst.open('rb') as f:f.seek(g.data_offset+norm.offset);self.assertEqual(f.read(norm.nbytes),original[norm.name][2])
        self.assertEqual(g.metadata['putare_full_ternary.version'],'1')
        self.assertEqual(json.loads(g.metadata['putare_full_ternary.inventory'])['tensors']['base.model.embed_tokens.weight']['embedding_scale'],8.0)
 def test_failed_quality_and_hash_reject_without_output(self):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src,_=fixture(root);dst=root/'result.gguf'
        with self.assertRaises(ValueError):export_gguf(src,root,dst,'0'*64)
        choice=json.loads((root/'selection.json').read_text());choice['primary']['passed']=False;(root/'selection.json').write_text(json.dumps(choice))
        with self.assertRaises(ValueError):export_gguf(src,root,dst,hashlib.sha256(src.read_bytes()).hexdigest())
        self.assertFalse(dst.exists())

class IntegrityTests(unittest.TestCase):
 def test_reserved_codes_and_missing_inventory_are_rejected(self):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src,_=fixture(root);dst=root/'out.gguf';digest=hashlib.sha256(src.read_bytes()).hexdigest()
        st=root/'main-fp32-scales.safetensors'
        from safetensors.torch import load_file
        tensors=load_file(str(st)); key='base.model.embed_tokens.packed.codes';tensors[key][0,0]=3
        save_file(tensors,str(st),metadata={'identity':'fixture','variant':'main'})
        manifest=root/'main-manifest.json';info=json.loads(manifest.read_text());info['digest']=hashlib.sha256(st.read_bytes()).hexdigest();manifest.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError,'reserved'):export_gguf(src,root,dst,digest)
        self.assertFalse(dst.exists())
        del info['tensors']['base.model.embed_tokens.packed'];manifest.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError,'inventory'):export_gguf(src,root,dst,digest)
        self.assertFalse(dst.exists())
 def test_final_norm_selection_replaces_only_norm_and_records_eps(self):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src,_=fixture(root);dst=root/'out.gguf'
        from safetensors.torch import load_file
        tensors=load_file(str(root/'main-fp32-scales.safetensors'))
        tensors['base.model.norm.codes']=torch.zeros(16,dtype=torch.uint8)
        tensors['base.model.norm.scales']=torch.ones(1,dtype=torch.float32)
        st=root/'with-final-norm-fp32-scales.safetensors';save_file(tensors,str(st),metadata={'identity':'fixture','variant':'with-final-norm'})
        m=json.loads((root/'main-manifest.json').read_text());m['variant']='with-final-norm';m['digest']=hashlib.sha256(st.read_bytes()).hexdigest()
        m['tensors']['base.model.norm']={'width':64,'rows':1,'group':64,'scale_dtype':'float32','code_packing':'openbonsai_2bit_v1','rotation':'none','eps':1e-6}
        (root/'with-final-norm-manifest.json').write_text(json.dumps(m))
        choice=json.loads((root/'selection.json').read_text());choice['selected']='with-final-norm';choice['final_norm']['passed']=True;(root/'selection.json').write_text(json.dumps(choice))
        export_gguf(src,root,dst,hashlib.sha256(src.read_bytes()).hexdigest());g=GGUF(dst)
        self.assertNotIn('base.model.norm.weight',{t.name for t in g.tensors})
        norm=json.loads(g.metadata['putare_full_ternary.inventory'])['tensors']['base.model.norm.weight']
        self.assertEqual(norm['eps'],1e-6);self.assertNotIn('signs',norm['fields'])


@pytest.mark.parametrize("gptq_format", ("putare_ternary_h64_g64_tied_first_v2", "putare_ternary_h64_g64_tied_lookup_v3"))
def test_export_candidate_keeps_experts_and_fp32_scales(tmp_path, gptq_format):
    from experiments.full_ternary_g4.export_gguf import export_v2_candidate
    src, original = fixture(tmp_path)
    manifest = {'gguf_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                'source_sha256': {'model.safetensors': 'a' * 64}}
    (tmp_path / 'source-manifest.json').write_text(json.dumps(manifest))
    gptq = tmp_path / 'gptq'
    gptq.mkdir()
    torch.save({'format': gptq_format, 'model_layers': 1,
                'quantized_layers': 1, 'linear_backend': 'reference'}, gptq / 'manifest.pt')
    def state(rows):
        return {'rows': rows, 'width': 64, 'packed_codes': torch.full((rows,16), 0x24, dtype=torch.uint8),
                's0': torch.full((rows,1), 0.25), 'log_mult': torch.zeros(rows,1),
                'signs': torch.tensor([1,-1]*32, dtype=torch.int8), 'chunk_rows': 512, 'output_dtype': 'torch.float32'}
    torch.save({'self_attn.q_proj':state(2)}, gptq / 'layer-000.pt')
    torch.save({'packed':state(4),'embed_scale':8.0}, gptq / 'tied.pt')
    scale={'base.model.layers.0.self_attn.q_proj.packed.log_mult':torch.full((2,1),0.69314718),
           'base.model.embed_tokens.packed.log_mult':torch.zeros(4,1)}
    checkpoint=tmp_path/'best-dust-scales-001.pt'
    recipe={'nrep':2}
    torch.save({'method':'dust','step':1,'recipe':recipe,'scales':scale},checkpoint)
    identity={'mode':'full','method':'dust','teacher':{'model.safetensors':'a'*64},
              'gptq_format':gptq_format,'linear_backend':'reference','dust_recipe':recipe}
    (tmp_path/'run-identity.json').write_text(json.dumps(identity))
    signature=lambda v:hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    rows=[{'id':'one','usable':True}]
    (tmp_path/'calibration.jsonl').write_text(json.dumps(rows[0])+'\n')
    (tmp_path/'trace-digests.json').write_text(json.dumps({'calibration':signature(rows)}))
    torch.save({'identity':signature({'run':signature(identity),'calibration':rows}),
                'quantized_layers':1,'format':identity['gptq_format'],'linear_backend':'reference'},gptq/'identity.pt')
    torch.save({'method':'dust','recipe':recipe,'done':1,'best_step':1},tmp_path/'dust-distill.pt')
    (tmp_path/'phase-metrics').mkdir()
    (tmp_path/'phase-metrics'/'dust.json').write_text(json.dumps({'status':'complete'}))
    for name in ('expert-before.json','expert-after.json'):
        (tmp_path/name).write_text(json.dumps({'sha256':'f'*64,'tensors':8}))
    dst=tmp_path/'v2.gguf'
    result=export_v2_candidate(src,gptq,checkpoint,tmp_path/'source-manifest.json',dst)
    out=GGUF(dst)
    assert result['quality']=='unvalidated'
    ext=json.loads(out.metadata['putare_full_ternary.inventory'])
    assert ext['quality']=='unvalidated' and ext['gptq_format']==gptq_format
    old=next(x for x in out.tensors if x.name=='base.model.layers.0.experts.experts.0.down.packed_codes')
    with dst.open('rb') as f:
        f.seek(out.data_offset+old.offset)
        assert f.read(old.nbytes)==original[old.name][2]
    t=next(x for x in out.tensors if x.name=='base.model.layers.0.self_attn.q_proj.weight.ternary.scales')
    with dst.open('rb') as f:
        f.seek(out.data_offset+t.offset)
        assert abs(struct.unpack('<f',f.read(4))[0] - 0.5)<1e-6
    codes=next(x for x in out.tensors if x.name=='base.model.layers.0.self_attn.q_proj.weight.ternary.codes')
    signs=next(x for x in out.tensors if x.name=='base.model.layers.0.self_attn.q_proj.weight.ternary.signs')
    with dst.open('rb') as f:
        f.seek(out.data_offset+codes.offset)
        assert f.read(codes.nbytes)==bytes([0x24])*(2*16)
        f.seek(out.data_offset+signs.offset)
        assert f.read(signs.nbytes)==bytes([1,255])*32
    assert len([x for x in out.tensors if x.name.startswith('base.model.embed_tokens.weight.ternary.')])==3
    proof={'sources':{'scales':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      'teacher':{'model.safetensors':'a'*64},
                      'gptq':{name:hashlib.sha256((gptq/name).read_bytes()).hexdigest()
                              for name in ('identity.pt','manifest.pt','tied.pt','layer-000.pt')}},
           'domains':{'aime':{},'lcb':{}}}
    norm=tmp_path/'norm.pt'
    torch.save({'format':'putare_final_norm_v1','primary_proof':proof,'width':64,'eps':1e-6,
                'state':{'packed_codes':torch.zeros(16,dtype=torch.uint8),
                         's0':torch.ones(1),'log_mult':torch.zeros(1)}},norm)
    release={'proof':proof,'selected':'with-final-norm','norm_path':str(norm),
             'norm_sha256':hashlib.sha256(norm.read_bytes()).hexdigest()}
    norm_dst=tmp_path/'norm.gguf'
    norm_result=export_v2_candidate(src,gptq,checkpoint,tmp_path/'source-manifest.json',norm_dst,_release=release)
    norm_gguf=GGUF(norm_dst)
    norm_info=json.loads(norm_gguf.metadata['putare_full_ternary.inventory'])['tensors']['base.model.norm.weight']
    assert norm_result['quality']=='passed' and norm_result['variant']=='with-final-norm'
    assert norm_info['eps']==1e-6 and set(norm_info['fields'])=={'codes','scales'}
    bad={**release,'proof':{'sources':{**proof['sources'],'scales':'wrong'},'domains':proof['domains']}}
    with pytest.raises(ValueError,match='proof'):
        export_v2_candidate(src,gptq,checkpoint,tmp_path/'source-manifest.json',tmp_path/'badproof.gguf',_release=bad)
    alien=tmp_path/'other'
    alien.mkdir()
    (alien/'best-dust-scales-001.pt').write_bytes(checkpoint.read_bytes())
    with pytest.raises(ValueError, match='same run'):
        export_v2_candidate(src,gptq,alien/'best-dust-scales-001.pt',tmp_path/'source-manifest.json',tmp_path/'other.gguf')


def test_export_v2_candidate_rejects_teacher_mismatch_and_legacy(tmp_path):
    from experiments.full_ternary_g4.export_gguf import export_v2_candidate
    src,_=fixture(tmp_path)
    destination=tmp_path/'v2.gguf'
    gptq=tmp_path/'gptq'
    gptq.mkdir()
    (tmp_path/'source-manifest.json').write_text(json.dumps({'gguf_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'source_sha256':{'model.safetensors':'b'*64}}))
    (tmp_path/'run-identity.json').write_text(json.dumps({'method':'dust','teacher':{'model.safetensors':'a'*64}}))
    torch.save({'format':'putare_dense_h64_g64_v1','model_layers':1,'quantized_layers':1},gptq/'manifest.pt')
    with pytest.raises(ValueError): export_v2_candidate(src,gptq,tmp_path/'missing.pt',tmp_path/'source-manifest.json',destination)
    assert not destination.exists()


def test_quality_export_requires_verified_205_and_writes_magi_manifest(tmp_path, monkeypatch):
    from experiments.full_ternary_g4 import export_gguf as exporter, evaluation205
    calls=[]
    proof={'sources':{'model':'m'},'domains':{'aime':{'identity_sha256':'a'},'lcb':{'identity_sha256':'b'}}}
    def verified(*args):
        calls.append('verified')
        return proof, {'aime':{'total':30},'lcb':{'total':175}}
    def candidate(source,gptq,scales,manifest,destination,*,_release=None):
        assert calls == ['verified']
        assert _release['proof']==proof and _release['selected']=='main'
        destination.write_bytes(b'packed-gguf')
        return {'output_sha256':hashlib.sha256(b'packed-gguf').hexdigest(),'variant':'main','quality':'passed'}
    monkeypatch.setattr(evaluation205,'verified_primary',verified)
    monkeypatch.setattr(exporter,'export_v2_candidate',candidate)
    dst=tmp_path/'candidate.gguf'
    result=exporter.export_v2_quality_gated('src','gptq','checkpoint','srcmanifest',dst,
        engine=object(),teacher_dir='teacher',snapshot='snapshot',primary_dirs={'aime':'a','lcb':'b'})
    side=json.loads(Path(result['manifest']).read_text())
    assert side['gguf_sha256']==hashlib.sha256(b'packed-gguf').hexdigest()
    assert side['quality']=='passed' and side['primary_proof']==proof
    def rejected(*args):
        raise ValueError('AIME regression')
    monkeypatch.setattr(evaluation205,'verified_primary',rejected)
    with pytest.raises(ValueError,match='regression'):
        exporter.export_v2_quality_gated('src','gptq','checkpoint','srcmanifest',tmp_path/'bad.gguf',
            engine=object(),teacher_dir='teacher',snapshot='snapshot',primary_dirs={'aime':'a','lcb':'b'})
    assert not (tmp_path/'bad.gguf').exists()
