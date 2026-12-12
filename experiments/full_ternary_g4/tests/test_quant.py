import unittest
import torch
from experiments.full_ternary_g4.quant import rotate, inverse_rotate, PackedTernary, TiedEmbedding, TiedHead, scale_parameters, gptq_quantize

class QuantTests(unittest.TestCase):
    def test_rotation_roundtrip_and_dot(self):
        torch.manual_seed(1)
        x=torch.randn(3,64); signs=torch.where(torch.arange(64)%2==0,1,-1).to(torch.int8)
        torch.testing.assert_close(inverse_rotate(rotate(x,signs),signs),x,atol=1e-6,rtol=1e-6)
    def test_tied_rotation_and_scale_gradients(self):
        torch.manual_seed(2)
        codes=torch.randint(-1,2,(7,64),dtype=torch.int8); scales=torch.rand(7,1)+0.1
        signs=torch.where(torch.arange(64)%2==0,1,-1).to(torch.int8)
        shared=PackedTernary(codes,scales,signs,chunk_rows=3)
        embed=TiedEmbedding(shared,2.0); head=TiedHead(shared)
        ids=torch.tensor([[0,3,6]]); x=torch.randn(1,3,64,requires_grad=True)
        embeddings=embed(ids); scores=head(x)
        w=inverse_rotate(codes.float()*scales,signs)
        torch.testing.assert_close(embeddings,2*w[ids],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(scores,torch.nn.functional.linear(x,w),atol=1e-5,rtol=1e-5)
        (scores.square().mean()+embeddings.square().mean()).backward()
        self.assertIsNotNone(shared.log_mult.grad);self.assertIsNotNone(x.grad)
        self.assertEqual(shared.log_mult.dtype,torch.float32)
        self.assertEqual(shared.packed_codes.numel(),7*64//4)
    def test_gptq_is_hessian_sensitive(self):
        torch.manual_seed(4)
        w=torch.randn(4,64); x=torch.randn(200,64);x[:,1]=x[:,0]*.95+x[:,1]*.1
        a,_=gptq_quantize(w,x.T@x/len(x),group=64)
        b,_=gptq_quantize(w,torch.eye(64),group=64)
        self.assertFalse(torch.equal(a,b))

class IntegrationTests(unittest.TestCase):
    def test_sequential_calibrate_save_reload_and_gradients(self):
        import tempfile
        from types import SimpleNamespace
        from torch import nn
        from experiments.full_ternary_g4.quant import calibrate,load_quantized,TiedEmbedding,TiedHead
        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj=nn.Linear(64,64,bias=False);self.k_proj=nn.Linear(64,64,bias=False)
                self.v_proj=nn.Linear(64,64,bias=False);self.o_proj=nn.Linear(64,64,bias=False)
            def forward(self,x):return self.o_proj(self.q_proj(x)+self.k_proj(x)+self.v_proj(x))
        class MLP(nn.Module):
            def __init__(self):
                super().__init__();self.gate_proj=nn.Linear(64,64,bias=False);self.up_proj=nn.Linear(64,64,bias=False);self.down_proj=nn.Linear(64,64,bias=False)
            def forward(self,x):return self.down_proj(torch.sigmoid(self.gate_proj(x))*self.up_proj(x))
        class Layer(nn.Module):
            def __init__(self):
                super().__init__();self.self_attn=Attention();self.mlp=MLP();self.router=nn.Module();self.router.proj=nn.Linear(64,4,bias=False);self.input_layernorm=nn.LayerNorm(64)
            def forward(self,x):
                x=x+self.self_attn(self.input_layernorm(x));return x+self.mlp(x)+self.router.proj(x).mean(-1,keepdim=True)
        class Emb(nn.Embedding):
            def __init__(self):super().__init__(80,64);self.scalar_embed_scale=8.0;self.register_buffer("embed_scale",torch.tensor(8.0),persistent=False)
            def forward(self,x):return super().forward(x)*self.scalar_embed_scale
        class Back(nn.Module):
            def __init__(self):super().__init__();self.embed_tokens=Emb();self.layers=nn.ModuleList([Layer()]);self.config=SimpleNamespace(hidden_size=64)
            def forward(self,input_ids,attention_mask=None,use_cache=False):
                x=self.embed_tokens(input_ids)
                for layer in self.layers:x=layer(x)
                return SimpleNamespace(last_hidden_state=x)
        class Base(nn.Module):
            def __init__(self):super().__init__();self.model=Back();self.lm_head=nn.Linear(64,80,bias=False);self.lm_head.weight=self.model.embed_tokens.weight
        class Model(nn.Module):
            def __init__(self):super().__init__();self.base=Base()
            def forward(self,x):return self.base.lm_head(self.base.model(x).last_hidden_state)
        torch.manual_seed(9);m=Model(); original=Model();original.load_state_dict(m.state_dict());resumed=Model();resumed.load_state_dict(m.state_dict());legacy=Model();legacy.load_state_dict(m.state_dict())
        batches=[{'input_ids':torch.randint(0,80,(2,10)),'attention_mask':torch.ones(2,10,dtype=torch.long)}]
        with tempfile.TemporaryDirectory() as d:
            calibrate(m,lambda:iter(batches),d,identity="fixture-v1")
            self.assertIsInstance(m.base.model.embed_tokens,TiedEmbedding)
            self.assertIsInstance(m.base.lm_head,TiedHead)
            self.assertIs(m.base.model.embed_tokens.packed,m.base.lm_head.packed)
            calibrate(resumed,lambda:iter([]),d,identity="fixture-v1")
            load_quantized(original,d)
            x=batches[0]['input_ids'];a=m(x);b=original(x)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(a,resumed(x))
            from pathlib import Path
            from experiments.full_ternary_g4.quant import PREVIOUS_GPTQ_FORMAT
            manifest_path=Path(d)/'manifest.pt'
            manifest=torch.load(manifest_path,weights_only=True)
            manifest['format']=PREVIOUS_GPTQ_FORMAT
            torch.save(manifest,manifest_path)
            load_quantized(legacy,d)
            torch.testing.assert_close(a,legacy(x))
            a.square().mean().backward()
            self.assertTrue(all(p.dtype==torch.float32 and p.grad is not None for p in scale_parameters(m)))
            self.assertTrue(all(not p.requires_grad for n,p in m.named_parameters() if not n.endswith('.log_mult')))

class ResumeTests(unittest.TestCase):
    def test_identity_is_required_and_checked_before_resume(self):
        import tempfile
        from pathlib import Path
        from experiments.full_ternary_g4.quant import _prepare_run
        with tempfile.TemporaryDirectory() as d:
            _prepare_run(Path(d),'teacher-data-sha',1)
            self.assertEqual(_prepare_run(Path(d),'teacher-data-sha',1),0)
            with self.assertRaises(ValueError): _prepare_run(Path(d),'other',1)
            with self.assertRaises(ValueError): _prepare_run(Path(d),None,1)

class NormTests(unittest.TestCase):
    def test_norm_matches_ternary_gain_and_trains_only_scale(self):
        from types import SimpleNamespace
        from torch import nn
        from experiments.full_ternary_g4.quant import quantize_final_norm
        class Norm(nn.Module):
            def __init__(self):
                super().__init__();self.eps=1e-6;self.with_scale=True;self.weight=nn.Parameter(torch.tensor([1.,0.,-1.,0.]*16))
            def forward(self,x):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps)*self.weight.float()).to(x.dtype)
        model=nn.Module();model.base=nn.Module();model.base.model=nn.Module();model.base.model.norm=Norm()
        x=torch.randn(2,64);expected=model.base.model.norm(x).detach()
        quantize_final_norm(model);out=model.base.model.norm(x)
        torch.testing.assert_close(out,expected)
        out.sum().backward();self.assertIsNotNone(model.base.model.norm.log_mult.grad)

class CachedInverseTests(unittest.TestCase):
    def test_cached_inverse_matches_independent_scalar_gptq(self):
        from experiments.full_ternary_g4.quant import _gptq_inverse, _gptq_with_inverse

        torch.manual_seed(18)
        weight = torch.randn(5, 64)
        inputs = torch.randn(110, 64)
        inverse, dead = _gptq_inverse(inputs.T @ inputs / 110, .01)
        actual, scales = _gptq_with_inverse(weight, inverse, dead, 64)
        expected = torch.zeros_like(actual)
        expected_scales = torch.empty_like(scales)
        for row in range(weight.shape[0]):
            values = weight[row].clone()
            ranked = values.abs().sort(descending=True).values
            prefix = ranked.cumsum(0)
            sizes = torch.arange(1, 65, dtype=values.dtype)
            best = (prefix.square() / sizes).argmax().item()
            alpha = prefix[best] / (best + 1)
            expected_scales[row, 0] = alpha
            for column in range(64):
                value = values[column]
                code = value.sign() if value.abs() > alpha / 2 else 0
                expected[row, column] = code
                error = (value - code * alpha) / inverse[column, column]
                values[column:] -= error * inverse[column, column:]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(scales, expected_scales, rtol=1e-6, atol=1e-6)

class MixedPrecisionTests(unittest.TestCase):
    def test_bfloat_activation_uses_float32_math_before_output_cast(self):
        torch.manual_seed(51)
        codes=torch.randint(-1,2,(5,64),dtype=torch.int8)
        scales=torch.tensor([[0.10123],[0.31465],[0.51111],[1.0111],[0.27288]])
        signs=torch.where(torch.arange(64)%2==0,1,-1).to(torch.int8)
        packed=PackedTernary(codes,scales,signs,chunk_rows=2)
        x=torch.randn(3,64).to(torch.bfloat16)
        expected=torch.nn.functional.linear(rotate(x.float(),signs),codes.float()*scales).to(torch.bfloat16)
        self.assertEqual(packed.linear(x).dtype,torch.bfloat16)
        torch.testing.assert_close(packed.linear(x),expected,rtol=0,atol=0)
        packed.output_dtype=torch.bfloat16
        expected_embed=inverse_rotate(codes.float()*scales,signs).to(torch.bfloat16)
        torch.testing.assert_close(packed.embedding(torch.arange(5)),expected_embed,rtol=0,atol=0)

class InterruptionTests(unittest.TestCase):
    def test_orphan_temp_does_not_block_run_identity(self):
        import tempfile
        from pathlib import Path
        from experiments.full_ternary_g4.quant import _prepare_run
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);orphan=p/('identity.pt.'+'a'*32+'.tmp');orphan.write_bytes(b'partial')
            self.assertEqual(_prepare_run(p,'same',1),0)
            self.assertTrue(orphan.exists())
            self.assertEqual(_prepare_run(p,'same',1),0)

class EmbeddingScaleTests(unittest.TestCase):
    def test_uses_rounded_source_buffer_scale(self):
        from types import SimpleNamespace
        from experiments.full_ternary_g4.quant import _effective_embed_scale
        embed=SimpleNamespace(embed_scale=torch.tensor(53.066),scalar_embed_scale=53.066)
        self.assertEqual(_effective_embed_scale(embed,torch.bfloat16),53.)


def test_gptq_row_chunking_keeps_codes_and_reports_progress():
    from experiments.full_ternary_g4.quant import _make_quant

    generator = torch.Generator().manual_seed(9)
    weight = torch.randn(7, 64, generator=generator)
    hessian = torch.diag(torch.linspace(0.5, 1.5, 64))
    chunks = []
    baseline = _make_quant(weight, hessian, 21, chunk_rows=7)
    chunked = _make_quant(weight, hessian, 21, chunk_rows=3,
                          progress=lambda done, total: chunks.append((done, total)))
    assert chunks == [(3, 7), (6, 7), (7, 7)]
    assert torch.equal(chunked.packed_codes, baseline.packed_codes)
    torch.testing.assert_close(chunked.s0, baseline.s0)


def test_tied_is_quantized_before_decoder_and_parallel_branches_are_captured_together(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    from experiments.full_ternary_g4 import quant

    class Emb(nn.Embedding):
        def __init__(self):
            super().__init__(16, 64)
            self.register_buffer('embed_scale', torch.tensor(2.0), persistent=False)
        def forward(self, ids):
            return super().forward(ids) * self.embed_scale
    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(64)
            self.self_attn = nn.Module()
            for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                setattr(self.self_attn, name, nn.Linear(64, 64, bias=False))
            self.router = nn.Module()
            self.router.proj = nn.Linear(64, 4, bias=False)
            self.mlp = nn.Module()
            for name in ('gate_proj', 'up_proj', 'down_proj'):
                setattr(self.mlp, name, nn.Linear(64, 64, bias=False))
        def forward(self, x):
            a = self.self_attn
            x = x + a.o_proj(a.q_proj(x) + a.k_proj(x) + a.v_proj(x))
            router = self.router.proj(x * 3).mean(-1, keepdim=True)
            return x + router + self.mlp.down_proj(self.mlp.gate_proj(x * 2) * self.mlp.up_proj(x * 2))
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = Emb()
            self.layers = nn.ModuleList([Layer(), Layer()])
            self.config = SimpleNamespace(hidden_size=64)
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            x = self.embed_tokens(input_ids)
            for layer in self.layers:
                x = layer(x)
            return SimpleNamespace(last_hidden_state=x)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Module()
            self.base.model = Backbone()
            self.base.lm_head = nn.Linear(64, 16, bias=False)
            self.base.lm_head.weight = self.base.model.embed_tokens.weight
    torch.manual_seed(31)
    model = Model()
    batch = {'input_ids': torch.tensor([[1, 2, 3, 4]]), 'attention_mask': torch.tensor([[1, 1, 1, 0]])}
    with torch.no_grad():
        hidden = model.base.model(**batch).last_hidden_state.reshape(-1, 64)[:3]
        hh = hidden.T @ hidden
        expected_head = hh / hh.trace()
    records = []
    captures = []
    real_capture = quant._capture
    def make(weight, hessian, seed, chunk_rows=512, progress=None, row_indices=None):
        if row_indices is not None:
            weight = weight[row_indices]
        records.append((weight.shape, hessian.detach().clone(), seed))
        return quant.PackedTernary(torch.zeros_like(weight, dtype=torch.int8),
                                   torch.ones(weight.shape[0], weight.shape[1] // 64),
                                   torch.ones(weight.shape[1], dtype=torch.int8))
    def capture(model, layer, paths, factory, device):
        captures.append((list(paths), isinstance(model.base.model.embed_tokens, quant.TiedEmbedding),
                         isinstance(layer.router.proj, quant.TernaryLinear),
                         isinstance(layer.mlp.gate_proj, quant.TernaryLinear)))
        return real_capture(model, layer, paths, factory, device)
    monkeypatch.setattr(quant, '_make_quant', make)
    monkeypatch.setattr(quant, '_capture', capture)
    quant.calibrate(model, lambda: iter([batch]), tmp_path, identity='calibration-v2')
    assert records[0][0] == (13, 64)
    assert records[1][0] == (3, 64)
    torch.testing.assert_close(records[0][1], expected_head)
    torch.testing.assert_close(records[1][1], expected_head + (16 / (3 * 64)) * torch.eye(64))
    assert all(entry[1] for entry in captures)
    paired = [entry for entry in captures if 'router.proj' in entry[0]]
    assert len(paired) == 2
    assert all(entry[0] == ['router.proj', 'mlp.gate_proj', 'mlp.up_proj'] for entry in paired)
    assert all(not entry[2] and not entry[3] for entry in paired)
    assert model.base.model.embed_tokens.packed is model.base.lm_head.packed


def test_direct_backend_rotates_and_restores_shape(monkeypatch):
    import sys
    from types import SimpleNamespace
    from experiments.full_ternary_g4 import quant
    packed = quant.PackedTernary(torch.ones(3, 64, dtype=torch.int8), torch.ones(3, 1),
                                  torch.tensor([-1, 1] * 32, dtype=torch.int8))
    x = torch.arange(128, dtype=torch.float32).reshape(1, 2, 64).to(torch.bfloat16)
    seen = []
    def linear(rotated, codes, s0, log_mult):
        seen.append(rotated.clone())
        return torch.ones(rotated.shape[0], codes.shape[0], dtype=torch.float32)
    monkeypatch.setitem(sys.modules, 'packed_hip', SimpleNamespace(linear=linear))
    packed.linear_backend = 'hip'
    with torch.no_grad():
        result = packed.linear(x)
    assert result.shape == (1, 2, 3) and result.dtype == x.dtype
    torch.testing.assert_close(seen[0], quant.rotate(x.float(), packed.signs).reshape(-1, 64))


def test_legacy_gptq_cannot_resume_as_new_recipe(tmp_path):
    import pytest
    from experiments.full_ternary_g4 import quant
    torch.save({'identity': 'same', 'quantized_layers': 1,
                'format': 'putare_dense_h64_g64_v1'}, tmp_path / 'identity.pt')
    with pytest.raises(ValueError, match='identity'):
        quant._prepare_run(tmp_path, 'same', 1)

def test_gptq_rounds_compensated_values_to_nearest_code():
    from experiments.full_ternary_g4.quant import _gptq_with_inverse

    # A diagonal inverse leaves each compensated value unchanged.
    values = torch.randn(1, 64, generator=torch.Generator().manual_seed(26))
    codes, scales = _gptq_with_inverse(values, torch.eye(64), torch.zeros(64, dtype=torch.bool), 64)
    reconstructed = codes.float() * scales
    alternatives = torch.stack((values.abs(), (values - scales).abs(), (values + scales).abs()))
    best_error = alternatives.min(dim=0).values
    torch.testing.assert_close((values - reconstructed).abs(), best_error)


def test_new_recipe_rejects_old_run_identity_but_still_recognizes_legacy_format(tmp_path):
    import pytest
    from experiments.full_ternary_g4 import quant

    torch.save({'identity': 'same', 'quantized_layers': 1,
                'format': 'putare_ternary_h64_g64_tied_first_v2',
                'linear_backend': 'reference'}, tmp_path / 'identity.pt')
    with pytest.raises(ValueError, match='identity'):
        quant._prepare_run(tmp_path, 'same', 1)
    assert 'putare_ternary_h64_g64_tied_first_v2' in quant.SUPPORTED_GPTQ_FORMATS


def test_tied_hessian_accounts_for_each_token_frequency(monkeypatch):
    from experiments.full_ternary_g4 import quant

    # Only token 1 occurs in the calibration set, so its lookup objective must
    # increase the isotropic term while unobserved rows keep the head objective.
    weight = torch.tensor([[0.2] * 64, [0.4] * 64, [0.6] * 64])
    head = torch.diag(torch.arange(1, 65, dtype=torch.float32))
    frequencies = torch.tensor([0, 5, 0])
    calls = []
    def fake_make(rows, hessian, seed, chunk_rows=512, progress=None, row_indices=None):
        if row_indices is not None:
            rows = rows[row_indices]
        calls.append((rows.clone(), hessian.clone()))
        if progress is not None:
            progress(rows.shape[0], rows.shape[0])
        marker = torch.ones_like(rows, dtype=torch.int8)
        return quant.PackedTernary(marker, rows[:, :1], torch.ones(64, dtype=torch.int8))
    monkeypatch.setattr(quant, '_make_quant', fake_make)

    updates = []
    packed = quant._make_tied_quant(weight, head, frequencies, 12,
                                    progress=lambda done, total: updates.append((done, total)))
    assert updates == [(2, 3), (3, 3)]
    assert len(calls) == 2
    torch.testing.assert_close(calls[0][0], weight[[0, 2]])
    torch.testing.assert_close(calls[1][0], weight[[1]])
    normalized_head = head / head.trace()
    torch.testing.assert_close(calls[0][1], normalized_head)
    torch.testing.assert_close(calls[1][1], normalized_head + 3 / 64 * torch.eye(64))
    torch.testing.assert_close(packed.s0, weight[:, :1])
    torch.testing.assert_close(packed._rows(slice(None), torch.float32)[:, 0],
                               torch.tensor([0.2, 0.4, 0.6]))


def test_gptq_scale_is_optimal_for_uncompensated_group():
    from experiments.full_ternary_g4.quant import _gptq_with_inverse

    values = torch.randn(1, 64, generator=torch.Generator().manual_seed(26))
    codes, scales = _gptq_with_inverse(values, torch.eye(64), torch.zeros(64, dtype=torch.bool), 64)
    magnitudes = values.abs().sort(descending=True).values
    sums = magnitudes.cumsum(dim=1)
    counts = torch.arange(1, 65, dtype=values.dtype)
    optimal = (sums.square() / counts).max()
    observed = values.square().sum() - (values - codes.float() * scales).square().sum()
    torch.testing.assert_close(observed, optimal, atol=1e-5, rtol=1e-6)



def test_indexed_rows_are_quantized_in_original_order_and_bounded_chunks():
    from experiments.full_ternary_g4.quant import _make_quant

    generator = torch.Generator().manual_seed(12)
    weights = torch.randn(9, 64, generator=generator)
    hessian = torch.eye(64)
    indices = torch.tensor([6, 1, 4, 0, 8])
    indexed = _make_quant(weights, hessian, 7, chunk_rows=2, row_indices=indices)
    direct = _make_quant(weights[indices], hessian, 7, chunk_rows=5)
    assert indexed.rows == indices.numel()
    assert torch.equal(indexed.packed_codes, direct.packed_codes)
    torch.testing.assert_close(indexed.s0, direct.s0)


def test_tied_frequency_objective_improves_synthetic_lookup_and_joint_error():
    from experiments.full_ternary_g4.quant import _make_quant, _make_tied_quant

    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(32, 64, generator=generator)
    ids = torch.tensor([0] * 100 + [1] * 30 + [2] * 10 + list(range(3, 20)))
    inputs = torch.randn(300, 64, generator=generator)
    inputs[:, :4] *= 3
    head_h = inputs.T @ inputs
    head_h = head_h / head_h.trace()
    embeddings = weight[ids]
    old_h = embeddings.T @ embeddings
    old_h = old_h / old_h.trace()
    old = _make_quant(weight, (head_h + old_h) / 2, 123, chunk_rows=16)
    new = _make_tied_quant(weight, head_h, torch.bincount(ids, minlength=32), 123)

    def errors(packed):
        restored = inverse_rotate(packed._rows(slice(None), torch.float32), packed.signs)
        difference = restored - weight
        lookup = difference[ids].square().sum() / ids.numel() / weight.shape[1]
        head = (difference @ head_h * difference).sum() / weight.shape[0]
        return lookup, lookup + head

    old_lookup, old_joint = errors(old)
    new_lookup, new_joint = errors(new)
    assert new_lookup < old_lookup
    assert new_joint < old_joint
