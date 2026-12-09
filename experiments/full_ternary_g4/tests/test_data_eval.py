import importlib.util, os, pathlib, tempfile, unittest
p=pathlib.Path(__file__).resolve().parents[1]/'data_eval.py'
spec=importlib.util.spec_from_file_location('data_eval',p)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class Tests(unittest.TestCase):
 def test_math_final_answer(self):
  self.assertTrue(m.grade_math('Steps 2 and 3. Final: 1,234', 'work #### 1234'))
  self.assertFalse(m.grade_math('42', '#### 43'))
 def test_code_rejects_danger_and_scores_safe(self):
  self.assertEqual(m.grade_code('def add(a,b):\n return a+b', [{'expression':'add(2,3)','expected':5}]), 'pass')
  self.assertEqual(m.grade_code('import os\ndef add(a,b):\n return 5', [{'expression':'add(2,3)','expected':5}]), 'unsupported')
 def test_overlap_fails_closed(self):
  with self.assertRaisesRegex(ValueError,'overlap'):
   m.check_disjoint({'train':[{'prompt':' Same  question '}], 'test':[{'prompt':'same question'}]})
 def test_incremental_identity(self):
  with tempfile.TemporaryDirectory() as d:
   path=pathlib.Path(d)/'scores.jsonl'; calls=[]
   cases=[{'id':'x','kind':'math','prompt':'p','expected':3}]
   def gen(p,n): calls.append(p); return '3'
   m.score_cases(cases,path,'model-a',gen); m.score_cases(cases,path,'model-a',gen)
   self.assertEqual(len(calls),1)
   with self.assertRaisesRegex(ValueError,'identity'): m.score_cases(cases,path,'model-b',gen)
 def test_long_cases_exact_tokens(self):
  class Tokens:
   def apply_chat_template(self, messages, **kw): return list(messages[0]['content'])
  cases=m.long_cases(Tokens())
  self.assertEqual(len(cases),20)
  self.assertTrue(all(len(c['prompt'])==1024 and str(c['expected']) in c['prompt'] for c in cases))
 def test_chat_encoding_enables_thinking(self):
  class Tokens:
   def apply_chat_template(self, messages, **kw):
    assert messages==[{'role':'user','content':'hello'}]
    assert kw['enable_thinking'] is True and kw['add_generation_prompt'] is True and kw['return_dict'] is False
    return [1,2,3]
  self.assertEqual(m.encode_prompt(Tokens(),'hello'),[1,2,3])
 def test_teacher_sampling_trace_and_reproducible_resume(self):
  import torch
  class Tokens:
   eos_token_id=99
   def apply_chat_template(self,messages,**kw):
    assert kw['enable_thinking'] is True
    return [1,2]
   def decode(self,ids,skip_special_tokens=False):
    assert skip_special_tokens is False
    return '<|channel>thought\nthink<channel|>42<end_of_turn>'
  class Model:
   generation_config=type('Config',(),{'eos_token_id':99})()
   config=type('Config',(),{'max_position_embeddings':262144})()
   def __init__(self): self.parameter=torch.nn.Parameter(torch.tensor(0.)); self.calls=[]
   def parameters(self): return iter([self.parameter])
   def generate(self,**kw):
    self.calls.append({k:v for k,v in kw.items() if not isinstance(v,torch.Tensor)})
    return torch.tensor([[1,2,3,4,99]])
  with tempfile.TemporaryDirectory() as d:
   model=Model(); path=pathlib.Path(d)/'trace.jsonl'
   cases=[{'id':'m','kind':'math','prompt':'p','reference':'42'}]
   rows=m.generate_teacher(model,Tokens(),cases,path,'v1',max_new_tokens=2048,seed=42)
   self.assertEqual(rows[0]['input_ids'],[1,2,3,4,99])
   self.assertEqual(rows[0]['loss_mask'],[0,0,1,1,1])
   self.assertTrue(rows[0]['usable'])
   self.assertEqual(rows[0]['stop_reason'],'eog')
   self.assertEqual(model.calls,[{'max_new_tokens':2048,'do_sample':True,'temperature':1.0,'top_p':.95,'top_k':64}])
   self.assertEqual(m.generate_teacher(model,Tokens(),cases,path,'v1',max_new_tokens=2048,seed=42),rows)
   self.assertEqual(len(model.calls),1)
   with self.assertRaisesRegex(ValueError,'identity'):
    m.generate_teacher(model,Tokens(),cases,path,'v1',max_new_tokens=2048,seed=43)
 def test_teacher_marks_incomplete_and_wrong_responses_unusable(self):
  import torch
  class Tokens:
   eos_token_id=99
   def apply_chat_template(self,messages,**kw): return [1,2]
   def decode(self,ids,skip_special_tokens=False): return '<|channel>thought\nreason<channel|>41'
  class Model:
   generation_config=type('Config',(),{'eos_token_id':99})()
   config=type('Config',(),{'max_position_embeddings':4})()
   def parameters(self): return iter([torch.nn.Parameter(torch.tensor(0.))])
   def generate(self,**kw): return torch.tensor([[1,2,3]])
  with tempfile.TemporaryDirectory() as d:
   row=m.generate_teacher(Model(),Tokens(),[{'id':'x','kind':'math','prompt':'p','reference':'42'}],pathlib.Path(d)/'t','id',max_new_tokens=9)[0]
   self.assertFalse(row['usable'])
   self.assertEqual(row['stop_reason'],'length')
   self.assertEqual(row['generation_limit'],1)
 def test_recover_torn_last_line(self):
  with tempfile.TemporaryDirectory() as d:
   path=pathlib.Path(d)/'r.jsonl'
   cases=[{'id':'a','kind':'math','prompt':'p','expected':-42}]
   rows=m.score_cases(cases,path,'v1',lambda p,n:'-42')
   with path.open('ab') as f: f.write(b'{\"truncated\":')
   self.assertEqual(m.score_cases(cases,path,'v1',lambda p,n: (_ for _ in ()).throw(Exception())),rows)
 def test_math_negative_and_reference_marker(self):
  self.assertTrue(m.grade_math('Answer: -42','first 5 #### -42'))
  self.assertFalse(m.grade_math('42','first 5 #### -42'))
 def test_truncated_complete_code_can_pass(self):
  with tempfile.TemporaryDirectory() as d:
   cases=[{'id':'c','kind':'code','prompt':'p','tests':['assert add(1,2)==3']}]
   rows=m.score_cases(cases,pathlib.Path(d)/'scores','id',lambda p,n: {'text':'def add(a,b): return a+b','truncated':True})
   self.assertEqual(rows[0]['status'],'pass')
   self.assertTrue(rows[0]['truncated'])
 def test_wasi_grader_is_used(self):
  class Grader:
   def grade(self,code,tests):
    assert tests==['assert add(1,2)==3']
    return 'pass'
  with tempfile.TemporaryDirectory() as d:
   cases=[{'id':'c','kind':'code','prompt':'p','tests':['assert add(1,2)==3']}]
   rows=m.score_cases(cases,pathlib.Path(d)/'scores','id',lambda p,n:'def add(a,b): return a+b',code_grader=Grader())
   self.assertEqual(rows[0]['status'],'pass')
 def test_gate_rejects_unsupported(self):
  with self.assertRaisesRegex(ValueError,'unscored'): m.quality_gate([{'id':'x','status':'pass'}],[{'id':'x','status':'unsupported'}], max_drop=0)
@unittest.skipUnless(os.environ.get('PUTARE_TEST_WASM'), 'WASI test runtime unavailable')
class WasiTests(unittest.TestCase):
 def test_isolated_grading_and_fuel(self):
  gp=pathlib.Path(__file__).resolve().parents[1]/'grader.py'
  spec=importlib.util.spec_from_file_location('grader',gp); g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
  runtime=g.WasiGrader(os.environ['PUTARE_TEST_WASM'])
  self.assertEqual(runtime.grade('def add(a,b): return a+b',['assert add(2,3)==5']), 'pass')
  self.assertEqual(runtime.grade('def add(a,b): return 0',['assert add(2,3)==5']), 'fail')
  self.assertEqual(runtime.grade('while True: pass',['assert True']), 'timeout')
  self.assertEqual(runtime.grade("open('/etc/passwd').read()",['assert True']), 'fail')
  self.assertEqual(runtime.grade("import socket; socket.socket()",['assert True']), 'fail')
  self.assertEqual(runtime.grade("import time; time.sleep(0.01)",['assert True']), 'fail')
  with tempfile.NamedTemporaryFile() as secret:
   self.assertEqual(runtime.grade('open('+repr(secret.name)+').read()',['assert True']), 'fail')
if __name__=='__main__': unittest.main()


def test_detects_heldout_match_in_raw_lcb_question():
    import pytest
    groups = {'calibration': [{'prompt': 'Sort   the list'}], 'distill': [{'prompt': 'Independent task'}]}
    heldout = [{'id': 'livecodebench:17', 'prompt': 'Wrapped instructions around the problem',
                'lcb_problem': {'question_content': 'sort the  list'}},
               {'id': 'aime2026:1', 'prompt': 'A different AIME task'}]
    with pytest.raises(ValueError, match='livecodebench:17'):
        m.validate_heldout_disjoint(groups, heldout)
    groups['calibration'][0]['prompt'] = 'A distinct math task'
    m.validate_heldout_disjoint(groups, heldout)


def test_explicit_shard_uses_subset_verification_and_preserves_range(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls=[]
    rows=[{'value':i} for i in range(10)]
    def load_dataset(repo, name, **kwargs):
        calls.append((repo,name,kwargs))
        if kwargs.get('data_files')=='data/train-00000-of-00050.parquet' and kwargs.get('verification_mode')!='no_checks':
            raise ValueError('full split size cannot verify a subset shard')
        return rows
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=load_dataset))
    shard={'repo':'nvidia/OpenCodeInstruct','revision':'pinned','split':'train',
           'data_files':'data/train-00000-of-00050.parquet','offset':3,'limit':2}
    assert m._load(shard)==[{'value':3},{'value':4}]
    assert calls[-1]==('nvidia/OpenCodeInstruct',None,{'split':'train','revision':'pinned',
        'token':False,'data_files':shard['data_files'],'verification_mode':'no_checks'})
    ordinary={'repo':'openai/gsm8k','name':'main','revision':'pinned','split':'train','offset':1,'limit':2}
    assert m._load(ordinary)==[{'value':1},{'value':2}]
    assert 'verification_mode' not in calls[-1][2]
    assert m._load({**ordinary,'data_files':'train.parquet'})==[{'value':1},{'value':2}]
    assert 'verification_mode' not in calls[-1][2]
    with __import__('pytest').raises(ValueError,match='shorter'):
        m._load({**shard,'offset':9,'limit':2})


def test_opencode_suite_validation_preserves_all_python_tests():
    import json
    suite=['assert solve(1)==2', 'value=solve(3)\nassert value==4']
    assert m._opencode_tests(json.dumps(suite))==(suite,None)
    for value,reason in [('{invalid','unit_tests_invalid_json'),
                         (json.dumps([]),'unit_tests_empty_suite'),
                         (json.dumps(['assert f(', 'assert f()']),'unit_tests_invalid_syntax'),
                         (json.dumps(['assert f()', 'f()']),'unit_tests_missing_assert'),
                         (json.dumps(['assert f()', '  ']),'unit_tests_invalid_entry'),
                         (json.dumps(['assert f()', 1]),'unit_tests_invalid_entry')]:
        assert m._opencode_tests(value)==(None,reason)


def test_build_data_carries_opencode_suite_and_marks_malformed(tmp_path,monkeypatch):
    import json
    config={'data':{
        'calibration':[{'repo':'nvidia/OpenCodeInstruct','revision':'v','split':'train','offset':0,'limit':64,
                        'domain':'code','prompt_field':'input','answer_field':'output'}],
        'train':[{'repo':'nvidia/OpenCodeInstruct','revision':'v','split':'train','offset':64,'limit':512,
                  'domain':'code','prompt_field':'input','answer_field':'output'}]}}
    def load(spec):
        rows=[]
        for n in range(spec['offset'],spec['offset']+spec['limit']):
            tests=['assert solve(1)==2','x=solve(3)\nassert x==4']
            rows.append({'input':f'unique-{n}', 'output':'code',
                         'unit_tests':json.dumps(tests if n!=64 else ['solve(1)'])})
        return rows
    monkeypatch.setattr(m,'long_cases',lambda _:[])
    dev=[{'prompt':f'dev-{i}'} for i in range(24)]
    groups,_=m.build_data(None,config,dev,tmp_path,loader=load,include_legacy_final=False)
    assert groups['calibration'][0]['tests']==['assert solve(1)==2','x=solve(3)\nassert x==4']
    assert 'tests' not in groups['distill'][0]
    assert groups['distill'][0]['test_exclusion_reason']=='unit_tests_missing_assert'
    assert groups['distill'][1]['tests']==['assert solve(1)==2','x=solve(3)\nassert x==4']
