import json
import threading
from pathlib import Path

import pytest

from experiments.dense31b import evaluation


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is True
        return {'input_ids': [[4, 5]], 'attention_mask': [[1, 1]]}

    def decode(self, tokens, skip_special_tokens=False):
        return '<|channel>thought\nreason<channel|>final answer<|turn|>'


class FakeModel:
    tokenizer = FakeTokenizer()
    def __init__(self): self.calls = []
    def generate(self, ids, **kwargs):
        self.calls.append(kwargs)
        return {'token_ids': [7, 8], 'prompt_tokens': 2, 'completion_tokens': 2, 'stop_reason': 'eog'}


def request():
    return {'model': 'google/gemma-4-31B-it', 'messages': [{'role': 'user', 'content': '2+2?'}],
            'max_tokens': 100, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}


def test_server_replays_persisted_response_and_uses_distinct_repeated_seed(tmp_path):
    model = FakeModel()
    service = evaluation.EvaluationService(model, tmp_path, 'a' * 64)
    first = service.complete(request())
    second = service.complete(request())
    assert first['choices'][0]['message'] == {'role': 'assistant', 'content': 'final answer', 'reasoning_content': 'reason'}
    assert len(model.calls) == 2 and model.calls[0]['seed'] != model.calls[1]['seed']
    other = FakeModel()
    resumed = evaluation.EvaluationService(other, tmp_path, 'a' * 64)
    assert resumed.complete(request()) == first
    assert resumed.complete(request()) == second
    assert other.calls == []
    with pytest.raises(ValueError, match='identity'):
        evaluation.EvaluationService(other, tmp_path, 'b' * 64)


def test_request_rejects_unsupported_sampling_and_bad_accounting(tmp_path):
    service = evaluation.EvaluationService(FakeModel(), tmp_path, 'a' * 64)
    with pytest.raises(ValueError): service.complete(request() | {'n': 2})
    with pytest.raises(ValueError): service.complete(request() | {'frequency_penalty': 0.2})
    with pytest.raises(ValueError): service.complete(request() | {'stop': ['abc']})


def test_report_rejects_incomplete_or_mismatched_pairs():
    a = {'status': 'success', 'accuracy': 75.0, 'sample_traces': [
        {'sample_key': 'one', 'attempt_idx': 0, 'is_correct': True},
        {'sample_key': 'two', 'attempt_idx': 0, 'is_correct': False},
        {'sample_key': 'three', 'attempt_idx': 0, 'is_correct': True},
        {'sample_key': 'four', 'attempt_idx': 0, 'is_correct': True}]}
    b = {'status': 'success', 'accuracy': 50.0, 'sample_traces': [
        {'sample_key': 'one', 'attempt_idx': 0, 'is_correct': False},
        {'sample_key': 'two', 'attempt_idx': 0, 'is_correct': True},
        {'sample_key': 'three', 'attempt_idx': 0, 'is_correct': False},
        {'sample_key': 'four', 'attempt_idx': 0, 'is_correct': True}]}
    data = evaluation.paired_suite('aime', a, b, expected_items=4)
    assert data['base_only'] == 2 and data['candidate_only'] == 1
    assert data['score_loss_pp'] == 25.0 and data['meets_90_percent'] is False
    with pytest.raises(ValueError): evaluation.paired_suite('aime', a, b, expected_items=30)
    with pytest.raises(ValueError): evaluation.paired_suite('aime', a, b | {'sample_traces': b['sample_traces'][:1]}, expected_items=4)


def test_http_stream_includes_reasoning_finish_and_usage(tmp_path):
    import urllib.request
    service = evaluation.EvaluationService(FakeModel(), tmp_path, 'a' * 64)
    server = evaluation.create_server(service, port=0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        url = f'http://127.0.0.1:{server.server_address[1]}/v1/chat/completions'
        body = json.dumps(request() | {'stream': True, 'stream_options': {'include_usage': True}}).encode()
        response = urllib.request.urlopen(urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}))
        lines = response.read().decode().splitlines()
        chunks = [json.loads(x[6:]) for x in lines if x.startswith('data: ') and x != 'data: [DONE]']
        assert chunks[0]['choices'][0]['delta']['reasoning_content'] == 'reason'
        assert chunks[0]['choices'][0]['finish_reason'] == 'stop'
        assert chunks[-1]['usage']['total_tokens'] == 4
        assert 'data: [DONE]' in lines
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_unclosed_thinking_is_not_returned_as_final_answer():
    assert evaluation.split_thinking('<|channel>thought\nunfinished thought') == ('', 'unfinished thought')
    assert evaluation.split_thinking('direct answer') == ('direct answer', None)
    assert evaluation.split_thinking('reason<channel|>42<turn|>') == ('42', 'reason')


def test_score_rejects_unequal_repeat_counts():
    left = {'status': 'success', 'accuracy': 50.0, 'sample_traces': [
        {'sample_key': 'one', 'attempt_idx': 0, 'is_correct': True},
        {'sample_key': 'two', 'attempt_idx': 0, 'is_correct': False}]}
    with pytest.raises(ValueError, match='repeat'):
        evaluation.paired_suite('aime', left, left, expected_items=2, expected_attempts=2)


def test_gpqa_repeats_use_source_question_and_compare_permutations():
    def row(attempt, permutation):
        return {'source_sample_idx': 3, 'sample_key': f'prompt-{attempt}', 'attempt_idx': attempt,
                'permutation': permutation, 'is_correct': True}
    result = {'status': 'success', 'accuracy': 100.0, 'sample_traces': [row(0, [0, 1]), row(1, [1, 0])]}
    report = evaluation.paired_suite('gpqa_diamond', result, result, expected_items=2, expected_attempts=2)
    assert report['both_correct'] == 2
    changed = {'status': 'success', 'accuracy': 100.0, 'sample_traces': [row(0, [1, 0]), row(1, [1, 0])]}
    with pytest.raises(ValueError, match='permutation'):
        evaluation.paired_suite('gpqa_diamond', result, changed, expected_items=2, expected_attempts=2)


def test_score_rejects_different_gold_or_prompt():
    a = {'status': 'success', 'accuracy': 100.0, 'sample_traces': [
        {'sample_key': 'one', 'attempt_idx': 0, 'is_correct': True, 'messages': ['x'], 'gold_answer': '1'}]}
    b = {'status': 'success', 'accuracy': 100.0, 'sample_traces': [
        {'sample_key': 'one', 'attempt_idx': 0, 'is_correct': True, 'messages': ['x'], 'gold_answer': '2'}]}
    with pytest.raises(ValueError, match='question'):
        evaluation.paired_suite('aime', a, b, expected_items=1)


def test_report_requires_pinned_clean_harness_and_same_run_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'EXPECTED_PROBLEMS', {suite: 1 for suite in evaluation.SUITES})
    monkeypatch.setattr(evaluation, 'EXPECTED_ATTEMPTS', {suite: 1 for suite in evaluation.SUITES})
    paths = {}
    for suite in evaluation.SUITES:
        trace = {'sample_key': 'sample', 'source_sample_idx': 0, 'attempt_idx': 0,
                 'is_correct': True, 'permutation': [0, 1]}
        row = {'status': 'success', 'accuracy': 100.0, 'eval_name': suite, 'thinking': True,
               'gbench': {'commit': evaluation.GBENCH_REVISION, 'dirty': False},
               'run_shape': {'thinking': True, 'max_output_tokens': 32768}, 'sample_traces': [trace]}
        base, candidate = tmp_path / f'{suite}-a.json', tmp_path / f'{suite}-b.json'
        base.write_text(json.dumps(row), encoding='utf-8')
        candidate.write_text(json.dumps(row), encoding='utf-8')
        paths[suite] = (base, candidate)
    assert evaluation.read_comparison(paths)['accepted'] is True
    path = paths['aime'][1]
    changed = json.loads(path.read_text(encoding='utf-8'))
    changed['run_shape']['max_output_tokens'] = 1
    path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(ValueError, match='configuration'):
        evaluation.read_comparison(paths)


def test_gpqa_public_source_is_hash_pinned_and_validates_rows(tmp_path):
    from experiments.dense31b import gbench_runner
    csv_file = tmp_path / 'gpqa.csv'
    csv_file.write_text('Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\nQ,A,B,C,D\n', encoding='utf8')
    expected = evaluation.file_sha256(csv_file)
    assert gbench_runner.read_gpqa(csv_file, expected, expected_rows=1)[0]['Correct Answer'] == 'A'
    with pytest.raises(ValueError, match='hash'):
        gbench_runner.read_gpqa(csv_file, '0' * 64, expected_rows=1)
    with pytest.raises(ValueError, match='rows'):
        gbench_runner.read_gpqa(csv_file, expected, expected_rows=198)


def test_code_generation_filter_restores_loader_on_failure():
    from experiments.dense31b import gbench_runner
    from types import SimpleNamespace
    dataset = SimpleNamespace(load_dataset=lambda name, **kwargs: ['old'])
    original = dataset.load_dataset
    def loader(*args, **kwargs):
        assert dataset.load_dataset('exec') == []
        assert dataset.load_dataset('other') == ['old']
        raise RuntimeError('failed')
    lcb = SimpleNamespace(_load_lcb_samples=loader, _LCB_EXEC_REPO='exec')
    gbench_runner.install_lcb_override(lcb, dataset)
    with pytest.raises(RuntimeError): lcb._load_lcb_samples()
    assert dataset.load_dataset is original


def test_stdio_tunnel_preserves_replies_and_errors(tmp_path):
    import io
    service = evaluation.EvaluationService(FakeModel(), tmp_path, 'a' * 64)
    source = io.StringIO(json.dumps({'method': 'identity'}) + '\n' +
                         json.dumps({'method': 'complete', 'body': request()}) + '\n' +
                         json.dumps({'method': 'invalid'}) + '\n')
    out = io.StringIO()
    evaluation.serve_pipe(service, source, out)
    answers = [json.loads(line) for line in out.getvalue().splitlines()]
    assert answers[0]['result']['identity'] == 'a' * 64
    assert answers[1]['result']['choices'][0]['message']['content'] == 'final answer'
    assert answers[2]['error']['type'] == 'ValueError'


def test_receipt_requires_same_model_and_changed_delta(tmp_path, monkeypatch):
    expected = {suite: 1 for suite in evaluation.SUITES}
    monkeypatch.setattr(evaluation, 'EXPECTED_PROBLEMS', expected)
    monkeypatch.setattr(evaluation, 'EXPECTED_ATTEMPTS', expected)
    records = {'base': {}, 'candidate': {}}
    for suite in evaluation.SUITES:
        for arm in records:
            trace = {'sample_key': 'sample', 'source_sample_idx': 0, 'attempt_idx': 0,
                     'is_correct': True, 'permutation': [0, 1]}
            result = {'status': 'success', 'accuracy': 100.0, 'eval_name': suite, 'thinking': True,
                      'gbench': {'commit': evaluation.GBENCH_REVISION, 'dirty': False},
                      'run_shape': {'thinking': True, 'max_output_tokens': 32768}, 'sample_traces': [trace]}
            path = tmp_path / f'{suite}-{arm}.json'
            path.write_text(json.dumps(result), encoding='utf-8')
            model = {'base_model_sha256': 'a' * 64,
                     'delta_manifest_sha256': None if arm == 'base' else 'b' * 64,
                     'runtime_sha256': 'c' * 64, 'evaluation_sha256': 'd' * 64, 'resident_layers': 0, 'device': 'cuda'}
            receipt = {'result_path': str(path), 'result_sha256': evaluation.file_sha256(path),
                       'suite': suite, 'returncode': 0, 'harness_clean': True, 'model': model, 'identity': evaluation.digest(model),
                       'gbench_runner_sha256': 'f' * 64, 'environment': {'numpy': '2.0'}, 'request_timeout_seconds': 86400}
            receipt['sha256'] = evaluation.digest(receipt)
            records[arm][suite] = receipt
    report = evaluation.comparison_receipt(records)
    assert report['base_model_sha256'] == 'a' * 64 and report['delta_manifest_sha256'] == 'b' * 64
    assert report['accepted'] and report['sha256'] == evaluation.digest({k: v for k, v in report.items() if k != 'sha256'})
    records['candidate']['aime']['model']['base_model_sha256'] = 'e' * 64
    with pytest.raises(ValueError, match='identity'):
        evaluation.comparison_receipt(records)


def test_lcb_decoder_rejects_executable_pickle():
    import base64
    import pickle
    import zlib
    from experiments.dense31b.gbench_runner import decode_lcb_tests
    valid = [{'input': '1', 'output': '1'}]
    payload = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(valid)))).decode()
    assert decode_lcb_tests(payload, 'private', 'x') == valid
    class Dangerous:
        def __reduce__(self): return (eval, ('1+1',))
    hostile = base64.b64encode(zlib.compress(pickle.dumps(Dangerous()))).decode()
    with pytest.raises(ValueError, match='invalid'):
        decode_lcb_tests(hostile, 'private', 'x')


def test_receipt_rejects_runtime_environment_change(tmp_path, monkeypatch):
    expected = {suite: 1 for suite in evaluation.SUITES}
    monkeypatch.setattr(evaluation, 'EXPECTED_PROBLEMS', expected)
    monkeypatch.setattr(evaluation, 'EXPECTED_ATTEMPTS', expected)
    records = {'base': {}, 'candidate': {}}
    for arm in records:
        for suite in evaluation.SUITES:
            model = {'base_model_sha256':'a'*64, 'delta_manifest_sha256':None if arm=='base' else 'b'*64,
                     'runtime_sha256':'c'*64,'evaluation_sha256':'d'*64,'resident_layers':0,'device':'cuda'}
            path = tmp_path / f'{arm}-{suite}.json'
            row = {'status':'success','accuracy':100.,'eval_name':suite,'thinking':True,
                   'gbench':{'commit':evaluation.GBENCH_REVISION,'dirty':None},
                   'run_shape':{'thinking':True}, 'sample_traces':[{'sample_key':'1','source_sample_idx':0,
                    'attempt_idx':0,'is_correct':True,'permutation':[0,1]}]}
            path.write_text(json.dumps(row),encoding='utf-8')
            receipt={'suite':suite,'returncode':0,'harness_clean':True,'identity':evaluation.digest(model),
                     'model':model,'result_path':str(path),'result_sha256':evaluation.file_sha256(path),
                     'gbench_runner_sha256':'f'*64,'environment':{'numpy':'2.0'},'request_timeout_seconds':86400}
            if arm == 'candidate' and suite == 'aime': receipt['environment']['numpy'] = '3.0'
            receipt['sha256'] = evaluation.digest(receipt)
            records[arm][suite]=receipt
    with pytest.raises(ValueError, match='environment'):
        evaluation.comparison_receipt(records)


def test_gate_uses_exact_counts_before_score_rounding():
    total = 12032
    def result(correct):
        return {'status': 'success', 'accuracy': round(correct / total * 100, 2),
                'sample_traces': [{'sample_key': str(i), 'attempt_idx': 0, 'is_correct': i < correct}
                                  for i in range(total)]}
    base, candidate = result(8003), result(7202)
    assert candidate['accuracy'] >= 0.9 * base['accuracy']
    assert evaluation.paired_suite('mmlu_pro', base, candidate, expected_items=total)['meets_90_percent'] is False


def test_lcb_decoder_rejects_invalid_test_records():
    import base64
    import pickle
    import zlib
    from experiments.dense31b.gbench_runner import decode_lcb_tests
    for value in ([{'input':'a'}, 'bad'], '[{"input":"a"},null]',
                  base64.b64encode(zlib.compress(pickle.dumps('[{"input":"a"},null]'))).decode()):
        with pytest.raises(ValueError, match='invalid'):
            decode_lcb_tests(value, 'private', 'x')


def test_acceptance_receipt_preserves_evaluation_device(tmp_path, monkeypatch):
    expected = {suite: 1 for suite in evaluation.SUITES}
    monkeypatch.setattr(evaluation, 'EXPECTED_PROBLEMS', expected)
    monkeypatch.setattr(evaluation, 'EXPECTED_ATTEMPTS', expected)
    records = {'base': {}, 'candidate': {}}
    for arm in records:
        for suite in evaluation.SUITES:
            model={'base_model_sha256':'a'*64, 'delta_manifest_sha256':None if arm=='base' else 'b'*64,
                   'runtime_sha256':'c'*64, 'evaluation_sha256':'d'*64, 'resident_layers':0, 'device':'cuda'}
            path=tmp_path/f'{arm}-{suite}.json'
            result={'status':'success','accuracy':100.,'eval_name':suite,'thinking':True,
                    'gbench':{'commit':evaluation.GBENCH_REVISION,'dirty':False},
                    'run_shape':{'thinking':True},'sample_traces':[{'sample_key':'1','source_sample_idx':0,
                     'attempt_idx':0,'is_correct':True,'permutation':[0,1]}]}
            path.write_text(json.dumps(result),encoding='utf-8')
            receipt={'suite':suite,'returncode':0,'harness_clean':True,'identity':evaluation.digest(model),
                     'model':model,'result_path':str(path),'result_sha256':evaluation.file_sha256(path),
                     'gbench_runner_sha256':'f'*64,'environment':{'numpy':'2.0'},'request_timeout_seconds':86400}
            receipt['sha256']=evaluation.digest(receipt)
            records[arm][suite]=receipt
    assert evaluation.comparison_receipt(records)['device'] == 'cuda'


def test_gbench_timeout_is_forwarded_and_sealed(tmp_path, monkeypatch):
    from experiments.dense31b import gbench_runner
    csv = tmp_path / 'gpqa.csv'
    csv.write_text('fixture', encoding='utf8')
    monkeypatch.setattr(gbench_runner, 'GPQA_SHA256', evaluation.file_sha256(csv))
    monkeypatch.setattr(evaluation, 'validate_harness', lambda p: Path(p))
    monkeypatch.setattr(evaluation, 'wsl_path', lambda p: '/mnt/d/fixture')
    monkeypatch.setattr(evaluation, 'wsl_environment', lambda p: {'python': '3.12'})
    identity = {'identity': evaluation.digest({'test': 1}), 'model': {'test': 1}}
    monkeypatch.setattr(evaluation, 'wsl_endpoint_identity', lambda *args: identity)
    ident = tmp_path / 'identity.json'
    ident.write_text(json.dumps(identity), encoding='utf8')
    results = tmp_path / 'results'
    def execute(command, check):
        assert 'GBENCH_REQUEST_TIMEOUT_S=86400' in command
        assert 'PUTARE_MMLU_TIMEOUT_S=86400' in command
        (results / 'eval_aime_result.json').write_text('{}', encoding='utf8')
        return type('Completed', (), {'returncode': 0})()
    monkeypatch.setattr(evaluation.subprocess, 'run', execute)
    out = evaluation.run_suite(tmp_path, '/python', tmp_path, 'http://localhost:8080/v1', results,
        'aime', identity_file=ident, gpqa_csv=csv, hf_cache=tmp_path/'cache', bwrap_bin='/bwrap',
        docker_bin='/docker', docker_host='unix:///sock', docker_config='/config', request_timeout_seconds=86400)
    assert out['request_timeout_seconds'] == 86400


def test_mmlu_timeout_override_rejects_invalid_values():
    from types import SimpleNamespace
    from experiments.dense31b.gbench_runner import install_mmlu_timeout
    target = SimpleNamespace(REQUEST_TIMEOUT_S=3600.0)
    install_mmlu_timeout(target, '86400')
    assert target.REQUEST_TIMEOUT_S == 86400
    with pytest.raises(ValueError): install_mmlu_timeout(target, '0')
