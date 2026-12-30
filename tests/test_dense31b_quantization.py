import gc
import hashlib
import json
import subprocess
import sys

import pytest
import torch

from experiments.dense31b.delta import DeltaStore
from experiments.dense31b.calibration import calibrate_mlp, load_calibration, tokenized_sha256
from experiments.dense31b.quantization import TernaryLinear, quantize_projection


def inputs():
    generator = torch.Generator().manual_seed(9)
    yield torch.randn(37, 128, generator=generator)
    yield torch.randn(11, 128, generator=generator)


def test_quantized_projection_uses_bounded_tiles_and_matches_explicit_weight():
    weight = torch.randn(7, 128, generator=torch.Generator().manual_seed(17))
    codes, scales, signs = quantize_projection(weight, inputs, group=64, tile_width=64, seed=2, row_chunk=3)
    layer = TernaryLinear(codes, scales, signs, group=64)
    x = next(inputs())[:4]
    explicit = layer.decoded_weight()
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, explicit), atol=2e-5, rtol=2e-5)
    assert codes.dtype == torch.uint8 and codes.shape == (7, 32)
    assert scales.shape == (7, 2) and torch.isfinite(scales).all()


def test_quantization_rejects_invalid_inputs_and_reserved_codes():
    weight = torch.ones(2, 128)
    weight[0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        quantize_projection(weight, inputs, group=64, tile_width=64)
    with pytest.raises(ValueError, match='reserved'):
        TernaryLinear(torch.full((2, 32), 3, dtype=torch.uint8), torch.ones(2, 2), torch.ones(128, dtype=torch.int8), group=64)
    with pytest.raises(ValueError, match='finite'):
        TernaryLinear(torch.zeros(2, 32, dtype=torch.uint8), torch.full((2, 2), float('inf')), torch.ones(128, dtype=torch.int8), group=64)


def test_delta_resume_verifies_all_identities_and_payload(tmp_path):
    base = tmp_path / 'base.gguf'
    base.write_bytes(b'base-model')
    store = DeltaStore.create(tmp_path / 'delta', base, 'b' * 64, {'group': 64})
    tensors = {'model.layers.0.mlp.gate_proj.weight': (
        torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 2), torch.ones(128, dtype=torch.int8), 64)}
    store.write_layer(0, tensors)
    resumed = DeltaStore.open(tmp_path / 'delta', base, 'b' * 64, {'group': 64})
    assert resumed.completed_layers == [0]
    restored = resumed.load_layer(0)
    assert torch.equal(restored[next(iter(tensors))][1], tensors[next(iter(tensors))][1])
    with pytest.raises(ValueError, match='identity'):
        DeltaStore.open(tmp_path / 'delta', base, 'c' * 64, {'group': 64})
    payload = tmp_path / 'delta' / resumed.manifest['layers']['0']['file']
    del restored
    gc.collect()
    payload.write_bytes(payload.read_bytes() + b'corruption')
    with pytest.raises(ValueError, match='hash'):
        DeltaStore.open(tmp_path / 'delta', base, 'b' * 64, {'group': 64})


def test_delta_detects_changed_base_and_duplicate_write(tmp_path):
    base = tmp_path / 'base.gguf'
    base.write_bytes(b'base')
    store = DeltaStore.create(tmp_path / 'delta', base, 'd' * 64, {'group': 64})
    values = {'w': (torch.zeros(1, 32, dtype=torch.uint8), torch.ones(1, 2), torch.ones(128, dtype=torch.int8), 64)}
    store.write_layer(0, values)
    with pytest.raises(ValueError, match='already'):
        store.write_layer(0, values)
    base.write_bytes(b'other')
    with pytest.raises(ValueError, match='identity'):
        DeltaStore.open(tmp_path / 'delta', base, 'd' * 64, {'group': 64})


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['tokenize'] is False and kwargs['enable_thinking'] is True
        return 'prompt' if kwargs['add_generation_prompt'] else 'promptanswer'

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens and '<|channel>thought\nreason\n<channel|>' in text
        return {'input_ids': [1, 2, 3, 4]}


def test_lock_recovers_after_process_exit_and_excludes_live_writer(tmp_path):
    from experiments.dense31b.delta import _writer_lock
    lock = tmp_path / '.write.lock'
    with _writer_lock(lock):
        with pytest.raises(OSError):
            with _writer_lock(lock):
                pass
    code = "from pathlib import Path; from experiments.dense31b.delta import _writer_lock; import sys,os; c=_writer_lock(Path(sys.argv[1])); c.__enter__(); print('locked',flush=True); sys.stdin.readline(); os._exit(17)"
    child = subprocess.Popen([sys.executable, '-c', code, str(lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'locked'
        with pytest.raises(OSError):
            with _writer_lock(lock):
                pass
        child.stdin.write('exit\n')
        child.stdin.flush()
        child.wait(timeout=10)
        with _writer_lock(lock):
            pass
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)


def test_batch_encoding_is_accepted(tmp_path):
    from transformers import BatchEncoding
    class BatchTokenizer(FakeTokenizer):
        def __call__(self, text, *, add_special_tokens):
            return BatchEncoding(super().__call__(text, add_special_tokens=add_special_tokens))
    rows = [dict(id=f'{domain}-{i}', domain=domain, messages=[{'role':'user','content':'q'}, {'role':'assistant','reasoning_content':'reason','content':'a'}]) for domain in ('math','code','ko','en') for i in range(16)]
    path = tmp_path / 'calibration.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    assert len(load_calibration(path, BatchTokenizer())['records']) == 64


def test_calibration_hashes_token_batches_and_rejects_truncation(tmp_path):
    path = tmp_path / 'calibration.jsonl'
    rows = [dict(id=f'{domain}-{i}', domain=domain, messages=[
        {'role': 'user', 'content': 'question'},
        {'role': 'assistant', 'reasoning_content': 'reason', 'content': 'answer'}])
        for domain in ('math', 'code', 'ko', 'en') for i in range(16)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    result = load_calibration(path, FakeTokenizer(), max_tokens=4, batch_size=3)
    assert result['source_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(result['records']) == 64 and len(result['batches']) == 22
    assert result['batches'][0]['input_ids'].shape == (3, 4)
    assert len(result['tokenized_sha256']) == 64
    with pytest.raises(ValueError, match='exceeds'):
        load_calibration(path, FakeTokenizer(), max_tokens=3)
    rows[-1]['id'] = rows[0]['id']
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        load_calibration(path, FakeTokenizer())


def test_layer_calibration_applies_gate_up_before_capturing_down(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import experiments.dense31b.calibration as calibration

    events = []
    class Runtime:
        model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2))

        def capture_inputs(self, layer, projections, batches):
            events.append(('capture', layer, tuple(projections)))
            return {name: [torch.ones(2, 128)] for name in projections}

        def read_tensor(self, name):
            events.append(('read', name))
            return torch.ones(2, 128)

        def replace_projection(self, layer, projection, codes, scales, signs, *, group):
            events.append(('replace', layer, projection))

    def fake_quant(weight, activations, *, group, tile_width, seed, row_chunk, device, damp):
        assert len(list(activations())) == 1
        return torch.zeros(2, 32, dtype=torch.uint8), torch.ones(2, 2), torch.ones(128, dtype=torch.int8)

    monkeypatch.setattr(calibration, 'quantize_projection', fake_quant)
    base = tmp_path / 'base.gguf'
    base.write_bytes(b'base')
    settings = {'group': 64, 'tile_width': 64, 'row_chunk': 2, 'damp': 0.01, 'seed': 0,
                'tokenized_sha256': tokenized_sha256([[1, 1, 1]])}
    store = DeltaStore.create(tmp_path / 'delta', base, 'a' * 64, settings)
    batches = [{'input_ids': torch.ones(1, 3, dtype=torch.long), 'attention_mask': torch.ones(1, 3, dtype=torch.long)}]
    calibrate_mlp(Runtime(), batches, store, device='cpu')
    assert store.completed_layers == [0, 1]
    first_down = events.index(('capture', 0, ('down_proj',)))
    assert events.index(('replace', 0, 'gate_proj')) < first_down
    assert events.index(('replace', 0, 'up_proj')) < first_down
    assert events.index(('replace', 0, 'down_proj')) < events.index(('capture', 1, ('gate_proj', 'up_proj')))
