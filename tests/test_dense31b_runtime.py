import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Gemma4ForCausalLM, Gemma4TextConfig


@pytest.fixture
def tiny_source(tmp_path):
    config = Gemma4TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, global_head_dim=16, hidden_size_per_layer_input=0,
        layer_types=['sliding_attention', 'full_attention'],
    )
    torch.manual_seed(42)
    model = Gemma4ForCausalLM(config).to(torch.bfloat16).eval()
    state = {f'model.language_model.{k.removeprefix("model.")}': v.clone().contiguous()
             for k, v in model.state_dict().items() if k != 'lm_head.weight'}
    save_file(state, str(tmp_path / 'model-00001-of-00001.safetensors'))
    (tmp_path / 'config.json').write_text(json.dumps({'text_config': config.to_dict()}))
    return tmp_path, model


def test_dense_gguf_roundtrip_forward_and_cache(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert, inspect
    from experiments.dense31b.runtime import DenseModel

    source, reference = tiny_source
    path = tmp_path / 'base.gguf'
    receipt = convert(source, path)
    details = inspect(path, verify=True)
    assert receipt['gguf_sha256'] == details['sha256']
    assert 'model.language_model.layers.0.mlp.gate_proj.weight' in details['tensors']
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
    reference.model.rotary_emb = Gemma4TextRotaryEmbedding(reference.config)
    reference.model.embed_tokens.embed_scale = torch.nn.Buffer(torch.tensor(reference.model.embed_tokens.scalar_embed_scale), persistent=False)
    tokens = torch.tensor([[3, 4, 5]])
    with torch.no_grad():
        expected = reference(tokens, use_cache=True)
        actual = loaded.model(tokens, use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        expected2 = reference(torch.tensor([[6]]), past_key_values=expected.past_key_values, use_cache=True)
        actual2 = loaded.model(torch.tensor([[6]]), past_key_values=actual.past_key_values, use_cache=True)
        torch.testing.assert_close(actual2.logits, expected2.logits, rtol=0, atol=0)


def test_capture_stops_after_selected_layer(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    seen = []
    handle = loaded.model.model.layers[1].register_forward_pre_hook(lambda *_: seen.append(True))
    captured = loaded.capture_inputs(0, ['gate_proj', 'up_proj'], [torch.tensor([[3, 4, 5]])])
    handle.remove()
    assert set(captured) == {'gate_proj', 'up_proj'}
    assert captured['gate_proj'][0].shape == (3, 64)
    torch.testing.assert_close(captured['gate_proj'][0], captured['up_proj'][0])
    assert not seen


def test_capture_omits_padded_tokens(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    batch = {'input_ids': torch.tensor([[3, 4, 5], [3, 4, 0]]),
             'attention_mask': torch.tensor([[1, 1, 1], [1, 1, 0]])}
    captured = loaded.capture_inputs(0, ['gate_proj'], [batch])
    assert captured['gate_proj'][0].shape == (5, 64)
    loaded.close()


def test_layerwise_matches_normal_capture(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel
    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    batches = [{'input_ids': torch.tensor([[3, 4, 5]]), 'attention_mask': torch.ones(1, 3, dtype=torch.long)}]
    expected = loaded.capture_inputs(1, ['gate_proj', 'down_proj'], batches)
    state = loaded.prepare_layerwise(batches, tmp_path / 'spool')
    loaded.advance_layerwise(state, 0)
    result = loaded.capture_layerwise(state, 1, ['gate_proj', 'down_proj'])
    for name in expected:
        torch.testing.assert_close(result[name][0], expected[name][0], rtol=0, atol=0)
    loaded.close()


def test_calibration_staging_reads_file_and_restores(tiny_source, tmp_path, monkeypatch):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel, _stage_calibration_layer, _unstage_layer
    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    model = DenseModel(path, device='cpu', load_tokenizer=False)
    layer = model.model.model.layers[0]
    previous = layer.mlp.gate_proj.weight
    orig_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, *args, **kw: self if args and args[0] == 'cuda' else orig_to(self, *args, **kw))
    _stage_calibration_layer(layer, 0, model.details['tensors'])
    assert layer.mlp.gate_proj.weight is not previous
    torch.testing.assert_close(layer.mlp.gate_proj.weight, previous, rtol=0, atol=0)
    _unstage_layer(layer, (), None)
    assert layer.mlp.gate_proj.weight is previous
    del previous, layer
    model.close()


def test_layerwise_quantization_matches_full_replay(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel
    from experiments.dense31b.delta import DeltaStore
    from experiments.dense31b.calibration import calibrate_mlp, calibrate_mlp_layerwise, tokenized_sha256
    source, _ = tiny_source
    base = tmp_path / 'base.gguf'
    convert(source, base)
    batches = [{'input_ids': torch.tensor([[3, 4, 5]]), 'attention_mask': torch.ones(1, 3, dtype=torch.long)}]
    settings = {'group': 64, 'tile_width': 64, 'row_chunk': 64, 'damp': 0.01, 'seed': 42,
                'tokenized_sha256': tokenized_sha256([[3, 4, 5]])}
    old = DeltaStore.create(tmp_path / 'old', base, 'a' * 64, settings)
    new = DeltaStore.create(tmp_path / 'new', base, 'a' * 64, settings)
    model = DenseModel(base, device='cpu', load_tokenizer=False)
    calibrate_mlp(model, batches, old, device='cpu')
    model.close()
    model = DenseModel(base, device='cpu', load_tokenizer=False)
    calibrate_mlp_layerwise(model, batches, new, device='cpu')
    model.close()
    for layer in range(2):
        left, right = old.load_layer(layer), new.load_layer(layer)
        assert set(left) == set(right)
        for name in left:
            for x, y in zip(left[name][:3], right[name][:3], strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_rejects_corrupt_tensor_and_existing_destination(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert, inspect

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    with pytest.raises(FileExistsError):
        convert(source, path)
    with path.open('r+b') as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match='hash'):
        inspect(path, verify=True)


def test_original_huggingface_load_matches_base(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, original = tiny_source
    official_path = tmp_path / 'official'
    original.save_pretrained(official_path, safe_serialization=True)
    reference = Gemma4ForCausalLM.from_pretrained(official_path, dtype=torch.bfloat16).eval()
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    with torch.no_grad():
        expected = reference(torch.tensor([[3, 4, 5]])).logits
        actual = loaded.model(torch.tensor([[3, 4, 5]])).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_close_releases_mapped_file(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    copied = loaded.read_tensor('model.language_model.embed_tokens.weight')
    loaded.close()
    assert copied.shape == (64, 64)
    path.unlink()


def test_close_protects_externally_referenced_model(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    external_model = loaded.model
    with pytest.raises(RuntimeError, match='referenced'):
        loaded.close()
    assert external_model.model.embed_tokens.weight[0, 0].isfinite()
    del external_model
    loaded.close()
    path.unlink()


def test_close_protects_tensor_views(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    loaded = DenseModel(path, device='cpu', load_tokenizer=False)
    view = loaded.model.model.embed_tokens.weight.data[0]
    with pytest.raises(RuntimeError, match='referenced'):
        loaded.close()
    assert view[0].isfinite()
    del view
    loaded.close()


def test_converter_rejects_missing_text_weight(tiny_source, tmp_path):
    from safetensors.torch import load_file
    from experiments.dense31b.gguf import convert

    source, _ = tiny_source
    shard = source / 'model-00001-of-00001.safetensors'
    data = load_file(str(shard))
    del data['model.language_model.layers.0.mlp.up_proj.weight']
    save_file(data, str(shard))
    path = tmp_path / 'invalid.gguf'
    with pytest.raises(ValueError, match='inventory'):
        convert(source, path)
    assert not path.exists()


def test_materialization_requires_pending_destination(tmp_path):
    from experiments.dense31b.gguf import materialize

    with pytest.raises(ValueError, match='pending'):
        materialize(tmp_path / 'base.gguf', tmp_path / 'delta', tmp_path / 'model.gguf', tmp_path / 'quality.json')


def test_smoke_compares_source_and_gguf_with_cached_decode(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import smoke

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    result = smoke(source, path, [3, 4, 5], device='cpu', decode_steps=2)
    assert result['logits_exact']
    assert result['source']['generated_tokens'] == result['gguf']['generated_tokens']
    assert result['gguf']['ttft_seconds'] > 0
    assert result['gguf']['decode_tps'] > 0


def test_cpu_streamed_layers_match_source_and_release(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel, smoke
    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    model = DenseModel(path, device='cpu', load_tokenizer=False, stream_cpu=True)
    assert all(p.device.type == 'meta' for layer in model.model.model.layers for p in layer.parameters())
    with torch.no_grad():
        output = model.model(torch.tensor([[3, 4, 5]]), use_cache=True)
        model.model(torch.tensor([[6]]), past_key_values=output.past_key_values, use_cache=True)
    assert all(p.device.type == 'meta' for layer in model.model.model.layers for p in layer.parameters())
    del output
    model.close()
    result = smoke(source, path, [3, 4, 5], device='cpu', decode_steps=2, stream_cpu=True)
    assert result['logits_exact'] and result['tokens_exact']


def test_rejects_cpu_resident_layers(tiny_source, tmp_path):
    from experiments.dense31b.gguf import convert
    from experiments.dense31b.runtime import DenseModel

    source, _ = tiny_source
    path = tmp_path / 'base.gguf'
    convert(source, path)
    with pytest.raises(ValueError, match='resident'):
        DenseModel(path, device='cpu', resident_layers=1, load_tokenizer=False)


def test_staging_restores_registered_parameters_and_buffers(monkeypatch):
    from types import SimpleNamespace
    from experiments.dense31b.runtime import _stage_layer, _unstage_layer

    class FakeTensor:
        def __init__(self, device, fail=False):
            self.device = SimpleNamespace(type=device)
            self.fail = fail
        def detach(self):
            return self
        def to(self, device):
            if self.fail:
                raise RuntimeError('transfer failure')
            return FakeTensor(device)

    class FakeLayer:
        def __init__(self):
            self._parameters = {'weight': FakeTensor('cpu')}
            self._buffers = {'scale': FakeTensor('cpu')}
        def modules(self):
            return [self]

    monkeypatch.setattr(torch.nn, 'Parameter', lambda value, requires_grad: value)
    layer = FakeLayer()
    original = layer._parameters['weight'], layer._buffers['scale']
    _stage_layer(layer, ())
    assert layer._parameters['weight'].device.type == 'cuda'
    assert layer._buffers['scale'].device.type == 'cuda'
    _unstage_layer(layer, (), None)
    assert (layer._parameters['weight'], layer._buffers['scale']) == original
    layer._buffers['scale'].fail = True
    with pytest.raises(RuntimeError, match='transfer failure'):
        _stage_layer(layer, ())
    assert (layer._parameters['weight'], layer._buffers['scale']) == original


def test_quality_gated_materialization_and_parity(tiny_source, tmp_path, monkeypatch):
    from experiments.dense31b.delta import DeltaStore
    from experiments.dense31b.gguf import convert, materialize
    from experiments.dense31b.parity import publish_pending, verify_pending
    from experiments.dense31b.quantization import quantize_projection
    from experiments.dense31b import evaluation

    source, _ = tiny_source
    base, delta = tmp_path / 'base.gguf', tmp_path / 'delta'
    pending, final = tmp_path / 'model.gguf.pending', tmp_path / 'model.gguf'
    quality, fixture, proof = tmp_path / 'quality.json', tmp_path / 'fixture.json', tmp_path / 'proof.json'
    convert(source, base)
    store = DeltaStore.create(delta, base, 'a' * 64, {'test': True})
    rng = torch.Generator().manual_seed(21)
    for layer in range(2):
        entries = {}
        for projection, rows, width in [('gate_proj', 128, 64), ('up_proj', 128, 64), ('down_proj', 64, 128)]:
            name = f'model.language_model.layers.{layer}.mlp.{projection}.weight'
            weights = torch.randn(rows, width, generator=rng)
            activations = torch.randn(16, width, generator=rng)
            codes, scales, signs = quantize_projection(weights, lambda: iter([activations]), group=64, tile_width=64)
            entries[name] = (codes, scales, signs, 64)
        store.write_layer(layer, entries)
    from experiments.dense31b.gguf import sha256
    import experiments.dense31b.runtime as runtime_module
    approved = {'accepted': True, 'device': 'cpu', 'resident_layers': 0,
                'runtime_sha256': sha256(runtime_module.__file__)}
    monkeypatch.setattr(evaluation, 'validate_acceptance', lambda *_: approved)
    materialize(base, delta, pending, quality)
    fixture.write_text(json.dumps([{'id': 'short', 'input_ids': [3, 4, 5]},
                                   {'id': 'long', 'input_ids': [3] * 1025}]), encoding='utf-8')
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        result = verify_pending(base, delta, pending, fixture, proof, quality=quality, device='cpu')
    finally:
        torch.set_num_threads(threads)
    assert result['status'] == 'exact'
    assert all(len(row['logits_sha256']) == 4 for row in result['rows'])
    approved['device'] = 'cuda'
    with pytest.raises(ValueError, match='parity receipt'):
        publish_pending(base, delta, pending, quality, proof, final)
    approved['device'] = 'cpu'
    approved['resident_layers'] = 1
    with pytest.raises(ValueError, match='parity receipt'):
        publish_pending(base, delta, pending, quality, proof, final)
    approved['resident_layers'] = 0
    published = publish_pending(base, delta, pending, quality, proof, final)
    assert published['sha256'] == result['pending_model_sha256']
    assert final.exists() and not pending.exists()


def test_materialize_rejects_unaccepted_quality(tiny_source, tmp_path):
    from experiments.dense31b.delta import DeltaStore
    from experiments.dense31b.gguf import convert, materialize

    source, _ = tiny_source
    base, delta = tmp_path / 'base.gguf', tmp_path / 'delta'
    pending, quality = tmp_path / 'model.gguf.pending', tmp_path / 'quality.json'
    convert(source, base)
    DeltaStore.create(delta, base, 'a' * 64, {'test': True})
    quality.write_text(json.dumps({'accepted': False}), encoding='utf-8')
    with pytest.raises(ValueError, match='quality receipt'):
        materialize(base, delta, pending, quality)
    assert not pending.exists()
