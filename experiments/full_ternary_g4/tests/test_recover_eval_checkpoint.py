import hashlib, importlib.util, json, pathlib, tempfile, unittest
p=pathlib.Path(__file__).resolve().parents[1]/'recover_eval_checkpoint.py'
spec=importlib.util.spec_from_file_location('recover_eval_checkpoint',p); r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)

class RecoveryTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup); self.path=pathlib.Path(self.temp.name)/'math.jsonl'
  self.cases=[{'id':f'gsm:{i}','kind':'math','dataset':'openai/gsm8k','prompt':f'p{i}','expected':i} for i in range(3)]
  self.identity=r.expected_identity('run',self.cases)
 def row(self,i): return {'identity':self.identity,'id':f'gsm:{i}','dataset':'openai/gsm8k','status':'pass','response':str(i),'truncated':False,'reason':None,'generation_limit':128}
 def setup_file(self, lines):
  raw=b''.join((json.dumps(x)+'\n').encode() if isinstance(x,dict) else x for x in lines); self.path.write_bytes(raw); return hashlib.sha256(raw).hexdigest()
 def test_salvage_and_apply_backup(self):
  sha=self.setup_file([self.row(0),b'{bad}\n',self.row(2)])
  plan=r.recover(self.path,'math',self.cases,'run',sha)
  self.assertEqual(plan['valid_count'],2); self.assertEqual(plan['missing_ids'],['gsm:1']); self.assertEqual(plan['invalid_lines'],[2]); self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(),sha)
  result=r.recover(self.path,'math',self.cases,'run',sha,apply=True)
  self.assertEqual(hashlib.sha256(pathlib.Path(result['backup']).read_bytes()).hexdigest(),sha)
  rows=[json.loads(x) for x in self.path.read_text().splitlines()]; self.assertEqual(rows,[self.row(0),self.row(2)])
  with self.assertRaisesRegex(ValueError,'sha256'): r.recover(self.path,'math',self.cases,'run',sha,apply=True)
 def test_reject_unknown_duplicate_identity_or_schema(self):
  for bad in [self.row(0),{**self.row(1),'id':'unknown'},{**self.row(1),'identity':'x'},{**self.row(1),'truncated':1}]:
   with self.subTest(bad=bad):
    sha=self.setup_file([self.row(0),bad])
    with self.assertRaises(ValueError): r.recover(self.path,'math',self.cases,'run',sha)
 def test_complete_report_restores_all_and_detects_conflicts(self):
  sha=self.setup_file([self.row(0),b'{bad}\n',self.row(2)])
  report={'math':{'complete':True,'rows':[self.row(i) for i in range(3)]}}
  result=r.recover(self.path,'math',self.cases,'run',sha,report=report)
  self.assertEqual(result['source'],'report'); self.assertEqual(result['missing_ids'],[])
  report['math']['rows'][0]['response']='conflict'
  with self.assertRaisesRegex(ValueError,'conflict'): r.recover(self.path,'math',self.cases,'run',sha,report=report)
 def test_legacy_recovery_does_not_resume_under_new_generation(self):
  helper=pathlib.Path(__file__).resolve().parents[1]/'data_eval.py'
  spec=importlib.util.spec_from_file_location('data_eval_resume',helper); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
  self.assertEqual(self.identity,m._digest({'run_id':'run','cases':self.cases,'scoring':'wasi-v1','generation':'chat-no-thinking-v1'}))
  sha=self.setup_file([self.row(0),b'{bad}\n',self.row(2)])
  r.recover(self.path,'math',self.cases,'run',sha,apply=True)
  class Grader: pass
  with self.assertRaisesRegex(ValueError,'identity'):
   m.score_cases(self.cases,self.path,'run',lambda prompt,n:'1',code_grader=Grader())
 def test_current_generation_recovers_and_resumes(self):
  helper=pathlib.Path(__file__).resolve().parents[1]/'data_eval.py'
  spec=importlib.util.spec_from_file_location('data_eval_current',helper); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
  self.identity=r.expected_identity('run',self.cases,generation='thinking-sampled-v1')
  self.assertEqual(self.identity,m._digest({'run_id':'run','cases':self.cases,'scoring':'wasi-v1','generation':'thinking-sampled-v1'}))
  row={**self.row(0),'generation_limit':262100,'raw_text':'thought and answer', 'stop_reason':'eog', 'seed':42,
       'sampling':{'temperature':1.0,'top_p':.95,'top_k':64},'enable_thinking':True}
  sha=self.setup_file([row,b'{bad}\n',self.row(2)])
  with self.assertRaises(ValueError):
   r.recover(self.path,'math',self.cases,'run',sha)
  r.recover(self.path,'math',self.cases,'run',sha,generation='thinking-sampled-v1',apply=True)
  class Grader: pass
  rows=m.score_cases(self.cases,self.path,'run',lambda prompt,n:'1',code_grader=Grader())
  self.assertEqual(len(rows),3); self.assertEqual(rows[0],row)
 def test_invalid_current_generation_attestation_rejected(self):
  self.identity=r.expected_identity('run',self.cases,generation='thinking-sampled-v1')
  row={**self.row(0),'sampling':{'temperature':0.0,'top_p':.95,'top_k':64},'enable_thinking':True}
  sha=self.setup_file([row])
  with self.assertRaisesRegex(ValueError,'sampling'):
   r.recover(self.path,'math',self.cases,'run',sha,generation='thinking-sampled-v1')
 def test_backup_collision_does_not_overwrite(self):
  sha=self.setup_file([self.row(0),b'{bad}\n'])
  backup=self.path.with_name(self.path.name+'.before-recovery.'+sha+'.bak'); backup.write_bytes(b'original backup')
  with self.assertRaises(FileExistsError): r.recover(self.path,'math',self.cases,'run',sha,apply=True)
  self.assertEqual(backup.read_bytes(),b'original backup')
  self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(),sha)
 def test_group_and_hash_fail_closed(self):
  sha=self.setup_file([self.row(0)])
  with self.assertRaises(ValueError): r.recover(self.path,'code',self.cases,'run',sha)
  with self.assertRaises(ValueError): r.recover(self.path,'math',self.cases,'run','0'*64)
 def test_reject_duplicate_json_keys(self):
  sha=self.setup_file([b'{"id":"x","id":"y"}\n'])
  with self.assertRaises(ValueError): r.recover(self.path,'math',self.cases,'run',sha)
if __name__=='__main__': unittest.main()
