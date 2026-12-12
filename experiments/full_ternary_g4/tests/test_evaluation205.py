import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class EvaluationBridgeTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / 'evaluation205.py'
        spec = importlib.util.spec_from_file_location('evaluation205', self.path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_standalone_bridge_loads_quant_from_requested_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundled, requested = root / 'bundle', root / 'legacy'
            bundled.mkdir()
            requested.mkdir()
            shutil.copyfile(self.path, bundled / 'evaluation205.py')
            contract = self.path.with_name('gptq_format.py')
            if contract.exists():
                shutil.copyfile(contract, bundled / contract.name)
            (bundled / 'quant.py').write_text(
                "PREVIOUS_GPTQ_FORMAT = 'v2'\nSUPPORTED_GPTQ_FORMATS = ('v2', 'v3')\n", encoding='utf-8')
            (requested / 'quant.py').write_text("FORMAT = 'older source'\n", encoding='utf-8')
            (requested / 'run.py').write_text('', encoding='utf-8')
            script = (
                "import sys; sys.path.insert(0,sys.argv[1]); import evaluation205; "
                "quant, run = evaluation205._experiment_modules(sys.argv[2]); "
                "assert quant.FORMAT == 'older source'"
            )
            result = subprocess.run([sys.executable, '-I', '-c', script, str(bundled), str(requested)],
                                    cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_fixed_protocol_matches_previous_evaluation(self):
        request = self.module.generation_request({'id': 'aime2026:1', 'tokens': [1, 2, 3]})
        self.assertEqual(request, {
            'id': 'aime2026:1', 'prompt_tokens': 3,
            'max_tokens': 262140, 'context_size': 262144,
            'sampling': {'temperature': 1.0, 'top_p': .95, 'top_k': 64},
            'seed': 42, 'enable_thinking': True, 'cache': 'q8_0', 'attempts': 1,
        })

    def test_engine_hooks_are_scoped_and_restored_on_failure(self):
        original_source, original_load = object(), object()
        engine = SimpleNamespace(source_identity=original_source, load_model=original_load,
                                 generation_request=self.module.generation_request)
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            with self.module.adapt_engine(engine):
                self.assertIs(engine.source_identity, self.module.source_identity)
                self.assertIs(engine.load_model, self.module.load_model)
                raise RuntimeError('failure')
        self.assertIs(engine.source_identity, original_source)
        self.assertIs(engine.load_model, original_load)

    def test_old_adamw_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Dust'):
            self.module.validate_checkpoint({'step': 32, 'scales': {'scale': 1}})
        with self.assertRaisesRegex(ValueError, 'Dust'):
            self.module.validate_checkpoint({'method': 'dust', 'step': 0, 'scales': {}})
        checkpoint = {'method': 'dust', 'step': 1, 'scales': {'scale': 1}}
        self.assertIs(self.module.validate_checkpoint(checkpoint), checkpoint)

    def test_candidate_loader_uses_dust_inventory_and_applies_saved_scales(self):
        import torch
        calls=[]
        recipe={'nrep':2,'draws':2,'sigma':0.01,'lr':0.1,'momentum':0.9}
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=262144),
                              eval=lambda: calls.append('eval'))
        def load_quantized(actual,path,*,linear_backend):
            self.assertIs(actual,model); self.assertEqual(linear_backend,'reference')
            calls.append('quantized')
        quant=SimpleNamespace(load_teacher=lambda path,device:model,load_quantized=load_quantized)
        def load_scales(params,values):
            self.assertEqual(params,{'attention': 'parameter'})
            self.assertEqual(values,{'attention': 'saved'})
            calls.append('scales')
        run=SimpleNamespace(expert_identity=lambda actual:{'expert':'same'},load_scales=load_scales)
        def dust_optimizer(actual,q,used_recipe):
            self.assertIs(actual,model); self.assertIs(q,quant); self.assertEqual(used_recipe,recipe)
            calls.append('inventory')
            return object(), {'attention':'parameter'}
        checkpoint={'method':'dust','step':1,'recipe':recipe,'scales':{'attention':'saved'}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'gptq').mkdir()
            dust=SimpleNamespace(dust_optimizer=dust_optimizer,__file__=str(root/'dust_distill.py'))
            (root/'run-identity.json').write_text(json.dumps({'sources':{'quant.py':'quant-hash','dust_distill.py':'quant-hash'}}))
            with patch.object(self.module,'_experiment_modules',return_value=(quant,run)), \
                 patch.object(self.module,'_sha256',return_value='quant-hash'), \
                 patch.dict(sys.modules,{'dust_distill':dust}), \
                 patch.object(torch,'load',return_value=checkpoint):
                actual=self.module.load_model('teacher',root/'gptq',root/'scales.pt','candidate',root,'cpu')
        self.assertIs(actual,model)
        self.assertEqual(calls,['quantized','inventory','scales','eval'])

    def test_full_gptq_accepts_v2_and_v3_only(self):
        manifest = {'format':'putare_ternary_h64_g64_tied_first_v2', 'model_layers':30,
                    'quantized_layers':30, 'linear_backend':'hip'}
        self.module.validate_gptq_manifest(manifest)
        self.module.validate_gptq_manifest({**manifest, "format": "putare_ternary_h64_g64_tied_lookup_v3"})
        with self.assertRaisesRegex(ValueError, 'GPTQ'):
            self.module.validate_gptq_manifest({**manifest,'format':'putare_dense_h64_g64_v1'})
        with self.assertRaisesRegex(ValueError, 'GPTQ'):
            self.module.validate_gptq_manifest({**manifest,'quantized_layers':1})

    def test_candidate_requires_selected_completed_dust_checkpoint(self):
        identity={'method':'dust','mode':'full','dust_recipe':{'seed':42}}
        checkpoint={'method':'dust','recipe':{'seed':42},'step':3,'scales':{'scale':1}}
        state={'method':'dust','recipe':{'seed':42},'done':8,'best_step':3}
        self.module.validate_dust_lineage(identity,checkpoint,state,{'status':'complete'},'best-dust-scales-003.pt')
        with self.assertRaisesRegex(ValueError,'Dust'):
            self.module.validate_dust_lineage(identity,checkpoint,{**state,'best_step':2},{'status':'complete'},'best-dust-scales-003.pt')
        with self.assertRaisesRegex(ValueError,'Dust'):
            self.module.validate_dust_lineage(identity,checkpoint,state,{'status':'failed'},'best-dust-scales-003.pt')

    def test_gptq_identity_binds_calibration_and_teacher_run(self):
        identity={'method':'dust','mode':'full'}
        calibration=[{'id':'a','usable':True,'input_ids':[1,2]}]
        traces={'calibration':self.module.signature(calibration)}
        gptq={'identity':self.module.signature({'run':self.module.signature(identity),'calibration':calibration}),
              'format':'putare_ternary_h64_g64_tied_first_v2','quantized_layers':30,'linear_backend':'reference'}
        self.module.validate_gptq_lineage(identity,calibration,traces,gptq)
        new_identity={**identity,'gptq_format':'putare_ternary_h64_g64_tied_lookup_v3'}
        newer={**gptq,'format':new_identity['gptq_format'],
               'identity':self.module.signature({'run':self.module.signature(new_identity),'calibration':calibration})}
        self.module.validate_gptq_lineage(new_identity,calibration,traces,newer)
        with self.assertRaisesRegex(ValueError,'GPTQ'):
            self.module.validate_gptq_lineage(new_identity,calibration,traces,{**newer,'format':gptq['format']})
        with self.assertRaisesRegex(ValueError,'calibration'):
            self.module.validate_gptq_lineage(identity,[{'id':'changed','usable':True}],traces,gptq)
        with self.assertRaisesRegex(ValueError,'GPTQ'):
            self.module.validate_gptq_lineage(identity,calibration,traces,{**gptq,'identity':'bad'})

    def test_cache_must_be_int8_for_k_and_v_with_fp16_scales(self):
        import torch
        layer = SimpleNamespace(keys=torch.zeros(1, dtype=torch.int8), values=torch.zeros(1, dtype=torch.int8),
                                key_scales=torch.zeros(1, dtype=torch.float16), value_scales=torch.zeros(1, dtype=torch.float16))
        self.module.verify_cache_storage(SimpleNamespace(layers=[layer]))
        layer.values = torch.zeros(1, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, 'Q8'):
            self.module.verify_cache_storage(SimpleNamespace(layers=[layer]))

    def test_generation_verifies_every_cache_layer_and_restores_factory(self):
        import torch
        import tools
        layers=[]
        class Layer:
            def __init__(self):
                self.keys=self.values=self.key_scales=self.value_scales=None
            def update(self, key, value):
                self.keys=torch.zeros(1,dtype=torch.int8)
                self.values=torch.zeros(1,dtype=torch.int8)
                self.key_scales=torch.zeros(1,dtype=torch.float16)
                self.value_scales=torch.zeros(1,dtype=torch.float16)
                return key,value
        def make_cache(config):
            layers[:]=[Layer(),Layer()]
            return SimpleNamespace(layers=layers)
        fake=SimpleNamespace(make_q8_cache=make_cache)
        def generate(update_all=True):
            from tools.putare_lcb_q8_cache import make_q8_cache
            cache=make_q8_cache(None)
            for layer in cache.layers if update_all else cache.layers[:1]: layer.update(1,2)
            return {'token_ids':[5]}
        with patch.dict(sys.modules,{'tools.putare_lcb_q8_cache':fake}), \
                patch.object(tools,'putare_lcb_q8_cache',fake,create=True):
            result=self.module._verified_generation(generate)
            self.assertEqual(result['kv_storage_verified'],{'key':'q8_0','value':'q8_0','layers':2})
            self.assertIs(fake.make_q8_cache,make_cache)
            with self.assertRaisesRegex(ValueError,'every attention layer'):
                self.module._verified_generation(generate,False)
            self.assertIs(fake.make_q8_cache,make_cache)

    def test_capacity_evidence_requires_both_profiles_and_full_length(self):
        evidence = {'teacher': {'context':262144,'update_completed':True},
                    'candidate': {'context':262144,'update_completed':True}}
        self.module.verify_capacity_evidence(evidence)
        evidence['candidate']['context'] = 4096
        with self.assertRaisesRegex(ValueError, 'context'):
            self.module.verify_capacity_evidence(evidence)
        with self.assertRaisesRegex(ValueError, 'profiles'):
            self.module.verify_capacity_evidence({'teacher':evidence['teacher']})

    def test_model_config_must_support_full_context(self):
        self.module.verify_model_context(SimpleNamespace(max_position_embeddings=262144))
        with self.assertRaisesRegex(ValueError,'context'):
            self.module.verify_model_context(SimpleNamespace(max_position_embeddings=4096))

    def test_norm_stage_requires_complete_primary_pass_for_both_domains(self):
        def report(n, lost=False):
            cases=[{'id':f'id:{i}','teacher':{'passed':True},'candidate':{'passed':not(lost and i==0)}} for i in range(n)]
            return {'total':n,'teacher_pass':n,'candidate_pass':n-int(lost),'cases':cases}
        good={'aime':report(30),'lcb':report(175)}
        self.module.validate_primary_reports(good)
        with self.assertRaisesRegex(ValueError,'complete'):
            self.module.validate_primary_reports({'aime':report(30)})
        with self.assertRaisesRegex(ValueError,'complete'):
            self.module.validate_primary_reports({'aime':report(29),'lcb':report(175)})
        with self.assertRaisesRegex(ValueError,'regression'):
            self.module.validate_primary_reports({'aime':report(30,True),'lcb':report(175)})
        bad=report(30); bad['candidate_pass']=29
        with self.assertRaisesRegex(ValueError,'counts'):
            self.module.validate_primary_reports({'aime':bad,'lcb':report(175)})

    def test_primary_gate_checks_complete_answers_and_actual_q8_storage(self):
        fail=[False]
        def check(directory,snapshot,teacher,gptq,scales,*,suite):
            size=30 if suite=='aime' else 175
            records=[{'id':f'{suite}:{i}'} for i in range(size)]
            return records,{'sources':{'model':'hash'}},{'requests':[{} for _ in records]}
        def answer(root,number,row,identity,request):
            evidence={'key':'q8_0','value':'q8_0','layers':30}
            if fail[0] and row['id']=='lcb:42': evidence['value']='bf16'
            return {'result':{'kv_storage_verified':evidence}}
        def compare(directory,snapshot,*,suite):
            size=30 if suite=='aime' else 175
            return {'total':size,'teacher_pass':size,'candidate_pass':size,
                    'cases':[{'id':f'{suite}:{i}','teacher':{'passed':True},'candidate':{'passed':True}}
                             for i in range(size)]}
        engine=SimpleNamespace(source_identity=object(),load_model=object(),generation_request=self.module.generation_request,
                               _check=check,compare=compare,_answer=answer,canonical_hash=lambda value:'hash')
        with tempfile.TemporaryDirectory() as d:
            dirs={name:Path(d)/name for name in ('aime','lcb')}
            for path in dirs.values():
                path.mkdir()
                (path/'identity.json').write_text('{}')
                (path/'runtime-identity.json').write_text('{"same":true}')
                (path/'comparison-report.json').write_text('{}')
            proof,reports=self.module.verified_primary(engine,dirs,'snapshot','teacher','gptq','scales')
            self.assertEqual(set(proof['domains']),{'aime','lcb'})
            self.assertEqual(reports['lcb']['total'],175)
            fail[0]=True
            with self.assertRaisesRegex(ValueError,'Q8'):
                self.module.verified_primary(engine,dirs,'snapshot','teacher','gptq','scales')

    def test_final_norm_selection_compares_domain_correct_counts(self):
        primary={'aime':{'teacher_pass':20,'candidate_pass':20},'lcb':{'teacher_pass':100,'candidate_pass':100}}
        norm={'aime':{'teacher_pass':20,'candidate_pass':19},'lcb':{'teacher_pass':100,'candidate_pass':101}}
        self.assertEqual(self.module.select_norm_variant(primary,norm),'main')
        norm['aime']['candidate_pass']=20
        self.assertEqual(self.module.select_norm_variant(primary,norm),'with-final-norm')
        norm['aime']['teacher_pass']=21
        with self.assertRaisesRegex(ValueError,'baseline'):
            self.module.select_norm_variant(primary,norm)

    def test_norm_adapter_only_changes_norm_profile(self):
        model=object(); normed=object(); calls=[]
        engine=SimpleNamespace(source_identity=lambda *a:None,load_model=lambda *a:None,
                               generation_request=self.module.generation_request)
        with patch.object(self.module,'validate_norm_artifact',return_value={'digest':'proof'}), \
             patch.object(self.module,'source_identity',return_value={'scales':'base'}), \
             patch.object(self.module,'load_model',return_value=model) as load, \
             patch.object(self.module,'apply_final_norm',return_value=normed) as apply:
            with self.module.adapt_norm_engine(engine,'norm.pt',{'proof':'frozen'}):
                result=engine.load_model('teacher','gptq','scales','teacher','src','cpu')
                self.assertIs(result,model); apply.assert_not_called()
                result=engine.load_model('teacher','gptq','scales','candidate','src','cpu')
                self.assertIs(result,normed); apply.assert_called_once()
                self.assertEqual([x.args[3] for x in load.call_args_list],['candidate','candidate'])
                self.assertEqual(engine.source_identity('teacher','gptq','scales')['variant'],'with-final-norm')

    def test_norm_artifact_binds_verified_primary_and_changes_only_norm(self):
        import torch
        spec=importlib.util.spec_from_file_location('quant_norm_test',self.path.parent/'quant.py')
        quant=importlib.util.module_from_spec(spec); spec.loader.exec_module(quant)
        class OriginalNorm(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight=torch.nn.Parameter(torch.linspace(.5,1.5,64))
                self.eps=1e-6; self.with_scale=True
        model=SimpleNamespace(base=SimpleNamespace(model=SimpleNamespace(norm=OriginalNorm(),sentinel=object())))
        sentinel=model.base.model.sentinel
        proof={'sources':{'scales':'fixed'},'domains':{'aime':'verified','lcb':'verified'}}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'final-norm.pt'
            with patch.object(self.module,'verified_primary',return_value=(proof,{})), \
                 patch.object(self.module,'load_model',return_value=model), \
                 patch.object(self.module,'_experiment_modules',return_value=(quant,None)):
                result=self.module.prepare_final_norm(None,{},'snapshot','teacher','gptq','scales',d,'cpu',path)
                artifact=self.module.validate_norm_artifact(path,proof)
                self.assertEqual(result['sha256'],artifact['digest'])
                self.assertIs(model.base.model.sentinel,sentinel)
                self.assertIsInstance(model.base.model.norm,quant.TernaryFinalNorm)
                with self.assertRaises(FileExistsError):
                    self.module.prepare_final_norm(None,{},'snapshot','teacher','gptq','scales',d,'cpu',path)
                with self.assertRaisesRegex(ValueError,'identity'):
                    self.module.validate_norm_artifact(path,{'other':'proof'})


if __name__ == '__main__':
    unittest.main()
