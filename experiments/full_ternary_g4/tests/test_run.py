from pathlib import Path
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import data_eval


def test_immutable_resume(tmp_path):
    path = tmp_path / 'run.json'
    run.assert_same_run(path, {'teacher': 'abc', 'group': 64})
    run.assert_same_run(path, {'group': 64, 'teacher': 'abc'})
    with pytest.raises(ValueError, match='identity'):
        run.assert_same_run(path, {'teacher': 'changed', 'group': 64})


def test_dust_training_runs_one_forward_only_step_and_resumes(tmp_path, monkeypatch):
    model = torch.nn.Module()
    model.scale = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    model.expert = torch.nn.Parameter(torch.tensor([7.0]), requires_grad=False)
    cache_dir = tmp_path / 'cache'
    run.save_tensor(cache_dir / '0000.pt', {'input_ids': torch.tensor([[1, 2]]),
                    'mask': torch.tensor([[True]]), 'indices': torch.tensor([[[0]]]),
                    'probabilities': torch.tensor([[[0.5]]])})
    calls = []
    def optimizer_factory(model, quant, recipe):
        return torch.optim.SGD([model.scale], lr=recipe['lr']), {'scale': model.scale}
    def step(model, quant, cache, optimizer, recipe, *, seed, token_chunk_size, progress):
        assert not torch.is_grad_enabled()
        calls.append(seed)
        with torch.no_grad():
            model.scale.add_(0.25)
        return {'loss': 1.5}
    monkeypatch.setitem(sys.modules, 'dust_distill', SimpleNamespace(dust_optimizer=optimizer_factory, dust_step=step))
    output = tmp_path / 'out'
    run.training_steps(model, None, cache_dir, 1, output, 'cpu', assess=None)
    assert calls == [42]
    assert model.scale.item() == 1.25
    assert model.expert.item() == 7.0
    checkpoint = run.load_tensor(output / 'dust-distill.pt')
    assert checkpoint['method'] == 'dust'
    assert checkpoint['done'] == 1
    model.scale.fill_(3.0)
    run.training_steps(model, None, cache_dir, 1, output, 'cpu', assess=None)
    assert calls == [42]
    assert model.scale.item() == 1.25


def test_local_default_selects_packed_depth_schedule_and_others_stay_per_site(monkeypatch):
    base = ['run.py', '--teacher-dir', 'teacher', '--run-dir', 'run', '--work-dir', 'work', '--mode', 'pilot']
    monkeypatch.setattr(sys, 'argv', [*base, '--local-rx9070xt'])
    options = run.arguments()
    assert (options.linear_backend, options.dust_schedule) == ('hip', 'depth10_prefix')

    monkeypatch.setattr(sys, 'argv', base)
    options = run.arguments()
    assert (options.linear_backend, options.dust_schedule) == ('reference', 'per_site')

    monkeypatch.setattr(sys, 'argv', [*base, '--local-rx9070xt', '--dust-credit', 'causal_suffix'])
    assert run.arguments().dust_schedule == 'per_site'

    monkeypatch.setattr(sys, 'argv', [*base, '--dust-schedule', 'depth10_prefix'])
    with pytest.raises(SystemExit):
        run.arguments()


def test_depth_grouped_training_warms_once_dispatches_packed_and_preserves_resume(tmp_path, monkeypatch):
    model = torch.nn.Module()
    model.scale = torch.nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    cache = tmp_path / 'cache'
    for i in range(2):
        run.save_tensor(cache / f'{i:04d}.pt', {'input_ids': torch.tensor([[1, 2, 3]])})
    events = []

    @contextmanager
    def packed_context(obj):
        assert obj is model and not torch.is_grad_enabled()
        events.append('packed')
        yield
        events.append('restored')

    def warm(obj, quant, tokens):
        assert obj is model and not torch.is_grad_enabled()
        events.append(('warm', tokens))

    def step(obj, quant, item, optimizer, recipe, *, seed, progress):
        assert obj is model and events[-1] == 'packed'
        events.append(('depth', seed))
        obj.scale.add_(0.25)
        return {'loss': 1.5}

    def optimizer(obj, quant, recipe):
        return torch.optim.SGD([obj.scale], lr=recipe['lr']), {'scale': obj.scale}

    def reject_old_step(*args, **kwargs):
        pytest.fail('per-site Dust used for the depth schedule')

    monkeypatch.setitem(sys.modules, 'dust_distill', SimpleNamespace(dust_optimizer=optimizer, dust_step=reject_old_step))
    monkeypatch.setitem(sys.modules, 'dust_depth_grouped', SimpleNamespace(
        depth_grouped_step=step, warm_depth_grouped_projection=warm))
    monkeypatch.setitem(sys.modules, 'expert_packed_hip', SimpleNamespace(packed_grouped_experts=packed_context))
    output = tmp_path / 'out'
    opts = {'expert_backend': 'hip', 'dust_schedule': 'depth10_prefix'}
    run.training_steps(model, None, cache, 2, output, 'cpu', **opts)
    assert events == [('warm', 3), 'packed', ('depth', 42), 'restored', 'packed', ('depth', 43), 'restored']
    assert run.load_tensor(output / 'dust-distill.pt')['dust_schedule'] == 'depth10_prefix'
    assert (output / 'dust-projection-warmup.json').is_file()
    run.training_steps(model, None, cache, 2, output, 'cpu', **opts)
    assert len(events) == 7
    with pytest.raises(ValueError, match='checkpoint'):
        run.training_steps(model, None, cache, 2, output, 'cpu', expert_backend='hip')


def test_trace_accepts_long_thinking_context():
    ids, mask = run.trace_tensors({'id':'long', 'input_ids':list(range(1200)),
                                   'loss_mask':[0] * 100 + [1] * 1100}, 'cpu')
    assert ids.shape == mask.shape == (1, 1200)


def test_expert_identity_covers_codes_and_scales_only():
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.register_buffer('codes', torch.tensor([0, 1, 2], dtype=torch.uint8))
    model.experts.register_parameter('scale', torch.nn.Parameter(torch.tensor([0.5]), requires_grad=False))
    model.register_parameter('router', torch.nn.Parameter(torch.tensor([2.0]), requires_grad=False))
    before = run.expert_identity(model)
    model.router.fill_(9)
    assert run.expert_identity(model) == before
    model.experts.codes[0] = 2
    assert run.expert_identity(model) != before
    model.experts.codes[0] = 0
    model.experts.scale.fill_(3)
    assert run.expert_identity(model) != before


def test_predust_resume_validates_lineage_and_all_artifacts(tmp_path):
    old = {'mode': 'pilot', 'method': 'dust', 'seed': 42,
           'teacher_max_new_tokens': 2048, 'sources': {'run.py': 'old', 'dust_distill.py': 'old', 'quant.py': 'same'}}
    new = {**old, 'sources': {'run.py': 'new', 'dust_distill.py': 'new', 'quant.py': 'same'}}
    case = {'id': 'pilot:math:001', 'kind': 'math', 'reference': '42', 'prompt': 'P'}
    key = run.signature(old)
    response_identity = data_eval._digest({'run_id': key, 'cases': [case], 'max_new_tokens': 2048,
                                          'seed': 42, 'generation': 'thinking-sampled-v1',
                                          'code_grading': 'safe-ast'})
    row = {'id': case['id'], 'identity': response_identity, 'usable': True,
           'status': 'pass', 'stop_reason': 'eog', 'input_ids': [1, 2], 'loss_mask': [0, 1]}
    run.save_json(tmp_path / 'run-identity.json', old)
    run.save_json(tmp_path / 'data-identity.json', {'pilot_case': case})
    (tmp_path / 'calibration.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    run.save_json(tmp_path / 'trace-digests.json', {'calibration': run.signature([row]), 'train': run.signature([row])})
    run.save_tensor(tmp_path / 'teacher-cache/0000.pt', {'trace_sha256': run.signature(row)})
    run.save_json(tmp_path / 'phase-metrics/gptq.json', {'status': 'complete'})
    run.save_json(tmp_path / 'phase-metrics/dust.json', {'status': 'failed'})
    q = tmp_path / 'gptq'
    run.save_tensor(q / 'identity.pt', {'identity': run.signature({'run': key, 'calibration': [row]}),
                    'quantized_layers': 30, 'format': 'putare_dense_h64_g64_v1'})
    run.save_tensor(q / 'manifest.pt', {'format': 'putare_dense_h64_g64_v1', 'model_layers': 30,
                                        'quantized_layers': 30})
    run.save_tensor(q / 'tied.pt', {})
    for i in range(30):
        run.save_tensor(q / f'layer-{i:03d}.pt', {})
    assert run.validate_pre_dust_resume(tmp_path, new, case, data_eval) == (key, [row])
    drift = {**new, 'sources': {**new['sources'], 'quant.py': 'changed'}}
    with pytest.raises(ValueError, match='identity'):
        run.validate_pre_dust_resume(tmp_path, drift, case, data_eval)
    (q / 'layer-005.pt').unlink()
    with pytest.raises(ValueError, match='layer'):
        run.validate_pre_dust_resume(tmp_path, new, case, data_eval)


def test_reuse_thinking_teacher_trace_for_fresh_gptq(tmp_path):
    teacher = {'model.safetensors': 'source'}
    old = {'mode': 'pilot', 'teacher': teacher, 'seed': 42, 'teacher_max_new_tokens': 2048}
    case = {'id': 'pilot:math:001', 'kind': 'math', 'reference': '42', 'prompt': 'P'}
    identity = data_eval._digest({'run_id': run.signature(old), 'cases': [case], 'max_new_tokens': 2048,
                                  'seed': 42, 'generation': 'thinking-sampled-v1', 'code_grading': 'safe-ast'})
    row = {'id': case['id'], 'identity': identity, 'status': 'pass', 'usable': True, 'stop_reason': 'eog',
           'enable_thinking': True, 'sampling': {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64},
           'seed': data_eval._case_seed(42,case['id']), 'input_ids': [1, 2], 'loss_mask': [0, 1]}
    run.save_json(tmp_path / 'run-identity.json', old)
    run.save_json(tmp_path / 'data-identity.json', {'pilot_case': case})
    run.save_json(tmp_path / 'trace-digests.json', {'calibration': run.signature([row]), 'train': run.signature([row])})
    (tmp_path / 'calibration.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    assert run.reuse_verified_pilot_trace(tmp_path, teacher, case, data_eval) == row
    with pytest.raises(ValueError, match='teacher'):
        run.reuse_verified_pilot_trace(tmp_path, {'model.safetensors': 'other'}, case, data_eval)
    row['sampling']['top_k'] = 32
    (tmp_path / 'calibration.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='trace'):
        run.reuse_verified_pilot_trace(tmp_path, teacher, case, data_eval)
