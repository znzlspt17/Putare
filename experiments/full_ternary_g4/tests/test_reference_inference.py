import unittest
import importlib.util, pathlib, sys
from unittest.mock import patch
import torch
from torch import nn
from experiments.full_ternary_g4.quant import PackedTernary, TernaryLinear, TiedEmbedding
from experiments.full_ternary_g4.reference_inference import reference_cache

class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.packed=PackedTernary(torch.randint(-1,2,(7,64),dtype=torch.int8),torch.rand(7,1),torch.ones(64,dtype=torch.int8),chunk_rows=3); self.layer=TernaryLinear(self.packed); self.embedding=TiedEmbedding(self.packed)
 def forward(self,x): return self.layer(x)

class CacheTests(unittest.TestCase):
 def test_cached_output_and_embedding_exact(self):
  m=Model().eval(); x=torch.randn(2,64); ids=torch.tensor([0,4]); orig=m.packed._rows
  with torch.no_grad():
   expected=m(x); emb=m.embedding(ids)
   with patch.object(m.packed,'_rows',wraps=orig) as called:
    with reference_cache(m,expert_max_bytes=0,packed_max_bytes=4096) as stats:
     a=m(x); b=m(x); e=m.embedding(ids)
     self.assertTrue(torch.equal(a,expected) and torch.equal(b,expected) and torch.equal(e,emb))
     self.assertEqual(called.call_count,4); self.assertEqual(stats['packed_hits'],3); self.assertLessEqual(stats['packed_bytes'],4096)
    self.assertEqual(stats['packed_bytes'],0)
 def test_budget_and_invalidation(self):
  m=Model().eval(); x=torch.randn(1,64)
  with torch.no_grad():
   expected=m(x)
   with reference_cache(m,expert_max_bytes=0,packed_max_bytes=0) as stats:
    self.assertTrue(torch.equal(expected,m(x))); self.assertGreater(stats['packed_budget_misses'],0)
   with reference_cache(m,expert_max_bytes=0,packed_max_bytes=4096):
    m(x); m.packed.log_mult.add_(1)
    with self.assertRaisesRegex(RuntimeError,'changed'): m(x)
 def test_grad_and_train_guards(self):
  m=Model().eval()
  with self.assertRaisesRegex(RuntimeError,'no_grad'):
   with reference_cache(m): pass
  with torch.no_grad(), reference_cache(m,expert_max_bytes=0,packed_max_bytes=0):
   with torch.enable_grad():
    with self.assertRaisesRegex(RuntimeError,'no_grad'): m(torch.ones(1,64))
   m.train()
   with self.assertRaisesRegex(RuntimeError,'eval'): m(torch.ones(1,64))
 def test_real_expert_cache_and_inference_mode(self):
  from experiments.expert80_ternary.putare_ternary import quantization as q
  from unittest.mock import patch
  layer=q.TernaryLinear(torch.tensor([[1,0,-1,1]],dtype=torch.int8),torch.tensor([[.5,.3]]),torch.tensor([1,-1,1,-1],dtype=torch.int8),4).eval()
  x=torch.tensor([[1.,2.,3.,4.]])
  with torch.no_grad():
   expected=layer(x)
   with patch.object(q,'unpack_codes',wraps=q.unpack_codes) as unpack:
    with reference_cache(layer,expert_max_bytes=1024,packed_max_bytes=0) as stats:
     with torch.inference_mode(): a=layer(x); b=layer(x)
     self.assertTrue(torch.equal(a,expected) and torch.equal(b,expected))
     self.assertEqual(unpack.call_count,1)
     self.assertGreater(stats['expert']['peak_cached_bytes'],0)
    self.assertEqual(stats['expert']['current_cached_bytes'],0)
 def test_same_packed_type_loaded_by_two_module_paths(self):
  path=pathlib.Path(__file__).resolve().parents[1]/'quant.py'
  spec=importlib.util.spec_from_file_location('quant',path)
  alternate=importlib.util.module_from_spec(spec); spec.loader.exec_module(alternate)
  self.assertIsNot(alternate.PackedTernary,PackedTernary)
  packed=alternate.PackedTernary(torch.ones((7,64),dtype=torch.int8),torch.ones(7,1),torch.ones(64,dtype=torch.int8),chunk_rows=3)
  model=alternate.TernaryLinear(packed).eval()
  with patch.dict(sys.modules,{'quant':alternate}):
   with torch.no_grad(), reference_cache(model,expert_max_bytes=0,packed_max_bytes=4096) as stats:
    x=torch.randn(1,64); first=model(x); second=model(x)
    self.assertTrue(torch.equal(first,second)); self.assertEqual(stats['packed_hits'],3)
 def test_packed_dtype_fallback(self):
  m=Model().eval(); x=torch.randn(2,64,dtype=torch.bfloat16)
  with torch.no_grad():
   expected=m(x)
   with reference_cache(m,expert_max_bytes=0,packed_max_bytes=4096):
    self.assertTrue(torch.equal(expected,m(x)))
 def test_exceptions_restore_method(self):
  m=Model().eval()
  with torch.no_grad():
   with self.assertRaisesRegex(ValueError,'example'):
    with reference_cache(m,expert_max_bytes=0,packed_max_bytes=4096): raise ValueError('example')
   self.assertNotIn('_rows',m.packed.__dict__)
if __name__=='__main__': unittest.main()
