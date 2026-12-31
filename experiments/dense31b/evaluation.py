"""Gemma 4 평가 실행기와 gBench 로컬 채팅 어댑터."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_ID = 'google/gemma-4-31B-it'
GBENCH_REVISION = '2bbf4a36407b374f7ba1f4cb78e0c8f1129536ee'
GOOGLE_SCORES = {'aime': 89.2, 'lcb': 80.0, 'mmlu_pro': 85.2, 'gpqa_diamond': 84.3}
SUITES = ('aime', 'gpqa_diamond', 'lcb', 'mmlu_pro')
EXPECTED_PROBLEMS = {'aime': 30, 'lcb': 1055, 'gpqa_diamond': 198, 'mmlu_pro': 12032}
EXPECTED_ATTEMPTS = {'aime': 4, 'lcb': 10, 'gpqa_diamond': 10, 'mmlu_pro': 1}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def split_thinking(text):
    text = text.replace('<turn|>', '').replace('<|turn|>', '').replace('<eos>', '').replace('<end_of_turn>', '')
    marker = '<|channel>thought\n'
    if text.startswith(marker):
        thought = text[len(marker):]
        if '<channel|>' not in thought:
            return '', thought
        reasoning, answer = thought.split('<channel|>', 1)
        return answer, reasoning
    # chat template can already end at the opening thought marker.
    if '<channel|>' in text:
        reasoning, answer = text.split('<channel|>', 1)
        return answer, reasoning
    return text, None


def normalize_request(body):
    if not isinstance(body, dict) or body.get('model') != MODEL_ID:
        raise ValueError('unsupported model')
    messages = body.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('messages required')
    for row in messages:
        if not isinstance(row, dict) or row.get('role') not in ('system', 'user', 'assistant') or not isinstance(row.get('content'), str):
            raise ValueError('only text chat messages are supported')
    if body.get('n', 1) != 1:
        raise ValueError('only one completion per request is supported')
    for field in ('frequency_penalty', 'presence_penalty'):
        if body.get(field, 0) not in (0, 0.0):
            raise ValueError('unsupported sampling penalty')
    if (body.get('stop') is not None or body.get('tools') is not None or body.get('response_format') is not None
            or body.get('logit_bias') is not None or body.get('logprobs') not in (None, False)
            or body.get('min_p', 0) not in (0, 0.0) or body.get('repetition_penalty', 1) not in (1, 1.0)
            or (body.get('chat_template_kwargs') or {}).get('enable_thinking', True) is not True):
        raise ValueError('unsupported completion option')
    max_tokens = body.get('max_completion_tokens', body.get('max_tokens'))
    if type(max_tokens) is not int or not 1 <= max_tokens <= 262143:
        raise ValueError('invalid token budget')
    temperature, top_p, top_k = body.get('temperature', 1.0), body.get('top_p', 1.0), body.get('top_k', 64)
    if (not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0
            or not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not 0 < top_p <= 1
            or type(top_k) is not int or top_k < 0):
        raise ValueError('invalid sampling parameters')
    seed = body.get('seed')
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError('invalid seed')
    return {'messages': messages, 'max_tokens': max_tokens, 'temperature': temperature,
            'top_p': top_p, 'top_k': top_k, 'seed': seed}


class EvaluationService:
    """실행 신원별 요청·응답을 저장하고 동일 순서의 재실행에 재사용한다."""
    def __init__(self, model, directory, identity, details=None):
        if not isinstance(identity, str) or not re.fullmatch(r'[a-f0-9]{64}', identity):
            raise ValueError('invalid model identity')
        self.model = model
        self.identity = identity
        self.details = details or {}
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.counts = {}
        identity_path = self.directory / 'identity.json'
        actual = {'model_identity': identity, 'model': self.details, 'gbench_revision': GBENCH_REVISION, 'thinking': True, 'mtp': False}
        if identity_path.exists():
            if json.loads(identity_path.read_text(encoding='utf-8')) != actual:
                raise ValueError('evaluation identity mismatch')
        else:
            atomic_json(identity_path, actual)

    def complete(self, body):
        request = normalize_request(body)
        request_hash = digest(request)
        with self.lock:
            index = self.counts.get(request_hash, 0)
            path = self.directory / 'answers' / request_hash / f'{index:06d}.json'
            if path.exists():
                saved = json.loads(path.read_text(encoding='utf-8'))
                if (saved.get('request') != request or saved.get('ordinal') != index
                        or saved.get('integrity') != digest({k: v for k, v in saved.items() if k != 'integrity'})):
                    raise ValueError('saved answer integrity mismatch')
                result = saved['response']
            else:
                seed = request['seed']
                if seed is None:
                    seed = int(hashlib.sha256(f'{request_hash}:{index}'.encode()).hexdigest()[:15], 16)
                encoded = self.model.tokenizer.apply_chat_template(
                    request['messages'], tokenize=True, add_generation_prompt=True, enable_thinking=True,
                    return_tensors='pt', return_dict=True)
                started = time.monotonic()
                output = self.model.generate(encoded['input_ids'], attention_mask=encoded.get('attention_mask'),
                                             max_new_tokens=request['max_tokens'], temperature=request['temperature'],
                                             top_p=request['top_p'], top_k=request['top_k'], seed=seed)
                tokens = output['token_ids']
                if (not isinstance(tokens, list) or any(type(t) is not int for t in tokens)
                        or output['completion_tokens'] != len(tokens)
                        or output['stop_reason'] not in ('eog', 'length')
                        or len(tokens) > request['max_tokens']
                        or (output['stop_reason'] == 'length' and len(tokens) != request['max_tokens'])):
                    raise ValueError('invalid model output')
                text = self.model.tokenizer.decode(tokens, skip_special_tokens=False)
                answer, reasoning = split_thinking(text)
                message = {'role': 'assistant', 'content': answer}
                if reasoning is not None:
                    message['reasoning_content'] = reasoning
                usage = {'prompt_tokens': output['prompt_tokens'], 'completion_tokens': len(tokens),
                         'total_tokens': output['prompt_tokens'] + len(tokens)}
                result = {'id': 'chatcmpl-' + request_hash[:20] + '-' + str(index), 'object': 'chat.completion',
                          'created': 0, 'model': MODEL_ID, 'choices': [{'index': 0, 'message': message,
                          'finish_reason': 'stop' if output['stop_reason'] == 'eog' else 'length'}], 'usage': usage}
                memory = {}
                try:
                    import psutil
                    info = psutil.Process().memory_info()
                    memory['process_rss_bytes'] = info.rss
                    memory['process_peak_rss_bytes'] = getattr(info, 'peak_wset', None)
                except (ImportError, OSError):
                    pass
                record = {'request': request, 'ordinal': index, 'seed': seed, 'token_ids': tokens,
                          'seconds': time.monotonic() - started, 'memory': memory, 'response': result}
                record['integrity'] = digest(record)
                atomic_json(path, record)
            self.counts[request_hash] = index + 1
            return result


def create_server(service, host='127.0.0.1', port=8080):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = canonical(payload)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/v1/putare/identity':
                self.reply(200, {'identity': service.identity, 'model': service.details})
            elif self.path == '/v1/models':
                self.reply(200, {'object': 'list', 'data': [{'id': MODEL_ID, 'object': 'model',
                           'max_model_len': 262144}]})
            else:
                self.reply(404, {'error': 'not found'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.reply(404, {'error': 'not found'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('invalid request size')
                body = json.loads(self.rfile.read(length))
                result = service.complete(body)
                if not body.get('stream', False):
                    self.reply(200, result)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                choice = result['choices'][0]
                prefix = {'id': result['id'], 'object': 'chat.completion.chunk', 'created': 0, 'model': MODEL_ID}
                message = choice['message'].copy()
                chunk = prefix | {'choices': [{'index': 0, 'delta': message, 'finish_reason': choice['finish_reason']}]}
                self.wfile.write(b'data: ' + canonical(chunk) + b'\n\n')
                if body.get('stream_options', {}).get('include_usage'):
                    self.wfile.write(b'data: ' + canonical(prefix | {'choices': [], 'usage': result['usage']}) + b'\n\n')
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.reply(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
            except Exception as exc:
                self.reply(500, {'error': {'message': str(exc), 'type': 'server_error'}})

    return ThreadingHTTPServer((host, port), Handler)


def _traces(suite, result):
    if result.get('status') != 'success' or not isinstance(result.get('sample_traces'), list):
        raise ValueError(f'{suite} result incomplete')
    result_map = {}
    for row in result['sample_traces']:
        category = str(row.get('category') or '')
        if suite == 'lcb' and (category == 'code_execution' or category.startswith('test_gen')):
            continue
        if row.get('scoring_excluded') or row.get('harness_error') or type(row.get('is_correct')) is not bool:
            raise ValueError(f'{suite} contains an unscored response')
        sample = row.get('source_sample_idx') if suite == 'gpqa_diamond' else row.get('sample_key', row.get('question_id'))
        attempt = row.get('attempt_idx', 0)
        if sample is None or not isinstance(attempt, int):
            raise ValueError(f'{suite} missing sample identity')
        key = (str(sample), attempt)
        if key in result_map:
            raise ValueError(f'{suite} duplicate sample')
        fingerprint = digest({'sample_key': row.get('sample_key'), 'permutation': row.get('permutation'),
                              'messages': row.get('messages'), 'gold_answer': row.get('gold_answer')})
        result_map[key] = (row['is_correct'], fingerprint)
    return result_map


def paired_suite(suite, base, candidate, *, expected_items=None, expected_attempts=None):
    left, right = _traces(suite, base), _traces(suite, candidate)
    if left.keys() != right.keys():
        raise ValueError(f'{suite} sample identities differ')
    expected = expected_items if expected_items is not None else EXPECTED_PROBLEMS[suite] * EXPECTED_ATTEMPTS[suite]
    if len(left) != expected:
        raise ValueError(f'{suite} incomplete: {len(left)}/{expected}')
    repetitions = expected_attempts if expected_attempts is not None else (1 if expected_items is not None else EXPECTED_ATTEMPTS[suite])
    samples = {}
    for sample, attempt in left:
        samples.setdefault(sample, set()).add(attempt)
    if any(len(attempts) != repetitions for attempts in samples.values()):
        raise ValueError(f'{suite} repeat counts differ from protocol')
    if any(left[k][1] != right[k][1] for k in left):
        raise ValueError(f'{suite} question or permutation differs')
    left = {k: row[0] for k, row in left.items()}
    right = {k: row[0] for k, row in right.items()}
    base_score, candidate_score = base.get('accuracy'), candidate.get('accuracy')
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 100 for x in (base_score, candidate_score)):
        raise ValueError(f'{suite} missing accuracy')
    computed_base, computed_candidate = 100 * sum(left.values()) / expected, 100 * sum(right.values()) / expected
    if abs(base_score - computed_base) > 0.011 or abs(candidate_score - computed_candidate) > 0.011:
        raise ValueError(f'{suite} score does not match complete traces')
    base_correct, candidate_correct = sum(left.values()), sum(right.values())
    return {'google_published_percent': GOOGLE_SCORES[suite], 'base_percent': base_score,
            'candidate_percent': candidate_score, 'score_loss_pp': base_score - candidate_score,
            'base_only': sum(a and not right[k] for k, a in left.items()),
            'candidate_only': sum(not a and right[k] for k, a in left.items()),
            'both_correct': sum(a and right[k] for k, a in left.items()),
            'both_wrong': sum(not a and not right[k] for k, a in left.items()),
            'base_correct': base_correct, 'candidate_correct': candidate_correct,
            'samples': expected, 'meets_90_percent': 10 * candidate_correct >= 9 * base_correct if base_correct else None}


def validate_harness(path):
    path = Path(path).resolve(strict=True)
    actual = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], check=True,
                            capture_output=True, text=True).stdout.strip()
    if actual != GBENCH_REVISION:
        raise ValueError('gBench revision differs from the pinned evaluation')
    dirty = subprocess.run(['git', '-C', str(path), 'status', '--porcelain'],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise ValueError('gBench tracked files have changed')
    return path


def wsl_path(path):
    return subprocess.run(['wsl.exe', '--exec', 'wslpath', '-a', str(Path(path).resolve())],
                          check=True, capture_output=True, text=True).stdout.strip()


def wsl_endpoint_identity(python, endpoint):
    script = 'import json,sys,urllib.request; print(json.dumps(json.load(urllib.request.urlopen(sys.argv[1],timeout=10))))'
    result = subprocess.run(['wsl.exe', '--exec', python, '-c', script, endpoint.rstrip('/') + '/putare/identity'],
                            check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def wsl_environment(python):
    script = ('import importlib.metadata as m,json,sys; '
              'names=["gbench","transformers","huggingface-hub","datasets","pandas","numpy","openai","tiktoken","aiohttp"]; '
              'versions={d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()}; '
              'print(json.dumps({"python":sys.version, **{k:versions.get(k) for k in names}},sort_keys=True))')
    result = subprocess.run(['wsl.exe', '--exec', python, '-c', script], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def run_suite(harness, python, tokenizer, endpoint, results, suite, *, identity_file, gpqa_csv, hf_cache, bwrap_bin, docker_bin, docker_host, docker_config, max_output_tokens=32768, limit=None, request_timeout_seconds=86400):
    if suite not in SUITES:
        raise ValueError('unknown benchmark')
    if not python.startswith('/') or not endpoint.startswith(('http://127.0.0.1:', 'http://localhost:')):
        raise ValueError('expected a WSL Python path and local endpoint')
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 262143:
        raise ValueError('invalid output token budget')
    if type(request_timeout_seconds) is not int or request_timeout_seconds <= 0:
        raise ValueError('invalid request timeout')
    harness = validate_harness(harness)
    result_path = Path(results).resolve()
    result_path.mkdir(parents=True, exist_ok=True)
    linux_harness, linux_results, linux_tokenizer, linux_runner, linux_csv = map(
        wsl_path, (harness, result_path, tokenizer, Path(__file__).with_name('gbench_runner.py'), gpqa_csv))
    from .gbench_runner import GPQA_SHA256
    if file_sha256(gpqa_csv) != GPQA_SHA256:
        raise ValueError('GPQA CSV digest differs')
    identity = json.loads(Path(identity_file).read_text(encoding='utf-8'))
    if identity.get('identity') != digest(identity.get('model')):
        raise ValueError('endpoint identity is invalid')
    if wsl_endpoint_identity(python, endpoint) != identity:
        raise ValueError('live endpoint identity differs')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('invalid sample limit')
    existing = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in result_path.rglob(f'eval_{suite}_*.json')}
    cache = Path(hf_cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if any((cache / name).exists() for name in ('token', 'stored_tokens')):
        raise ValueError('benchmark cache contains authentication material')
    env = ['HF_HUB_DISABLE_IMPLICIT_TOKEN=1', 'HF_TOKEN=', f'HF_HOME={wsl_path(cache)}',
           'GBENCH_LCB_VERSION=release_v6', 'GBENCH_LCB_INCLUDE_TEST_GEN=0',
           'GBENCH_LCB_INCLUDE_SELF_REPAIR=0', f'PYTHONPATH={linux_harness}',
           f'PATH={bwrap_bin}:{docker_bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           f'DOCKER_HOST={docker_host}', f'DOCKER_CONFIG={docker_config}',
           f'GBENCH_REQUEST_TIMEOUT_S={request_timeout_seconds}',
           f'PUTARE_MMLU_TIMEOUT_S={request_timeout_seconds}']
    command = ['wsl.exe', '--cd', linux_harness, '--exec', 'env', *env, python, linux_runner, suite, linux_csv,
               '--evals-only', '--remote-endpoint', endpoint, '--models', MODEL_ID,
               '--tokenizer', linux_tokenizer, '--evals', suite, '--eval-thinking',
               '--eval-concurrency', '1', '--sandboxes', '1', '--max-output-tokens',
               str(max_output_tokens), '--results-dir', linux_results]
    if limit is not None:
        command.extend(['--eval-limit', str(limit)])
    run = {'gbench_revision': GBENCH_REVISION, 'suite': suite, 'tokenizer': linux_tokenizer,
           'max_output_tokens': max_output_tokens, 'request_timeout_seconds': request_timeout_seconds,
           'thinking': True, 'mtp': False,
           'endpoint': endpoint, 'command': command, 'identity': identity['identity'], 'model': identity['model'],
           'gbench_runner_sha256': file_sha256(Path(__file__).with_name('gbench_runner.py')),
           'environment': wsl_environment(python),
           'started_unix': time.time()}
    run_path = result_path / f'putare-{suite}-run.json'
    if run_path.exists():
        previous = json.loads(run_path.read_text(encoding='utf-8'))
        for key in ('gbench_revision', 'suite', 'tokenizer', 'max_output_tokens', 'request_timeout_seconds', 'thinking', 'mtp', 'endpoint', 'command', 'identity', 'model', 'gbench_runner_sha256', 'environment'):
            if previous.get(key) != run.get(key):
                raise ValueError('benchmark run identity differs')
    atomic_json(run_path, run)
    started = time.monotonic()
    try:
        outcome = subprocess.run(command, check=False)
        run['returncode'] = outcome.returncode
    finally:
        run['elapsed_seconds'] = time.monotonic() - started
        atomic_json(run_path, run)
    if run['returncode']:
        raise RuntimeError(f'gBench {suite} failed with status {run["returncode"]}')
    validate_harness(harness)
    if wsl_environment(python) != run['environment']:
        raise ValueError('benchmark environment changed during run')
    if (json.loads(Path(identity_file).read_text(encoding='utf-8')) != identity
            or wsl_endpoint_identity(python, endpoint) != identity):
        raise ValueError('endpoint identity changed during run')
    fresh = [p for p in result_path.rglob(f'eval_{suite}_*.json')
             if p not in existing or (p.stat().st_mtime_ns, p.stat().st_size) != existing[p]]
    if len(fresh) != 1:
        raise ValueError('gBench did not produce exactly one suite result')
    run['harness_clean'] = True
    run['result_path'] = str(fresh[0].resolve())
    run['result_sha256'] = file_sha256(fresh[0])
    run['sha256'] = digest(run)
    atomic_json(run_path, run)
    return run


def read_comparison(paths):
    results = {}
    for suite in SUITES:
        base_path, candidate_path = paths[suite]
        base_path, candidate_path = Path(base_path), Path(candidate_path)
        a = json.loads(base_path.read_text(encoding='utf-8'))
        b = json.loads(candidate_path.read_text(encoding='utf-8'))
        for field in ('eval_name', 'thinking', 'temperature', 'max_tokens_sent', 'n_shot', 'dataset', 'lcb_version', 'contest_date_range', 'run_shape', 'canonical_sync'):
            if a.get(field) != b.get(field):
                raise ValueError(f'{suite} run configuration differs: {field}')
        if a.get('eval_name') != suite or a.get('thinking') is not True:
            raise ValueError(f'{suite} result has wrong benchmark or thinking mode')
        for result in (a, b):
            provenance = result.get('gbench')
            if not isinstance(provenance, dict) or provenance.get('commit') != GBENCH_REVISION or provenance.get('dirty') is True:
                raise ValueError(f'{suite} does not come from the pinned clean gBench revision')
            shape = result.get('run_shape')
            if not isinstance(shape, dict) or shape.get('thinking') is not True:
                raise ValueError(f'{suite} missing run configuration')
        results[suite] = paired_suite(suite, a, b)
        results[suite]['base_result_sha256'] = file_sha256(base_path)
        results[suite]['candidate_result_sha256'] = file_sha256(candidate_path)
        results[suite]['google_comparable'] = False
        results[suite]['google_comparison_note'] = ('Google release settings are not fully published; '
            'the gBench settings and any leaderboard_comparable_reason are recorded in the source result.')
    return {'gbench_revision': GBENCH_REVISION, 'suites': results,
            'accepted': all(row['meets_90_percent'] is True for row in results.values())}



def serve_pipe(service, source, destination):
    for line in source:
        try:
            command = json.loads(line)
            if command.get('method') == 'identity':
                result = {'identity': service.identity, 'model': service.details}
            elif command.get('method') == 'complete':
                result = service.complete(command['body'])
            else:
                raise ValueError('unknown pipe method')
            response = {'result': result}
        except Exception as exc:
            response = {'error': {'type': type(exc).__name__, 'message': str(exc)}}
        destination.write(canonical(response).decode('utf-8') + '\n')
        destination.flush()


class PipeService:
    def __init__(self, command, cwd):
        self.lock = threading.Lock()
        self.process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=None, text=True, encoding='utf-8', bufsize=1)
        result = self.call({'method': 'identity'})
        self.identity, self.details = result['identity'], result['model']

    def call(self, payload):
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError('model pipe process exited')
            self.process.stdin.write(canonical(payload).decode('utf-8') + '\n')
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError('model pipe closed before response')
            response = json.loads(line)
            if 'error' in response:
                raise ValueError(response['error']['message'])
            return response['result']

    def complete(self, body):
        return self.call({'method': 'complete', 'body': body})


def comparison_receipt(records):
    if set(records) != {'base', 'candidate'} or any(set(records[arm]) != set(SUITES) for arm in records):
        raise ValueError('missing benchmark receipts')
    paths = {}
    identities = {}
    runner_sha = None
    environment = None
    request_timeout = None
    for arm in ('base', 'candidate'):
        for suite in SUITES:
            entry = records[arm][suite]
            if (entry.get('sha256') != digest({k: v for k, v in entry.items() if k != 'sha256'})
                    or entry.get('suite') != suite or entry.get('returncode') != 0 or entry.get('harness_clean') is not True
                    or entry.get('identity') != digest(entry.get('model'))):
                raise ValueError(f'{suite} run identity or receipt differs')
            path = Path(entry['result_path'])
            if file_sha256(path) != entry['result_sha256']:
                raise ValueError(f'{suite} result digest differs')
            current_timeout = entry.get('request_timeout_seconds')
            if type(current_timeout) is not int or current_timeout <= 0:
                raise ValueError('benchmark request timeout is missing')
            if request_timeout is not None and request_timeout != current_timeout:
                raise ValueError('benchmark request timeout differs')
            request_timeout = current_timeout
            current_environment = entry.get('environment')
            if not isinstance(current_environment, dict) or not current_environment:
                raise ValueError('benchmark environment is missing')
            if environment is not None and environment != current_environment:
                raise ValueError('benchmark environment changed')
            environment = current_environment
            current_runner = entry.get('gbench_runner_sha256')
            if not re.fullmatch(r'[a-f0-9]{64}', str(current_runner)):
                raise ValueError('benchmark adapter identity is missing')
            if runner_sha is not None and runner_sha != current_runner:
                raise ValueError('benchmark adapter identity changed')
            runner_sha = current_runner
            model = entry['model']
            if arm in identities and identities[arm] != model:
                raise ValueError(f'{arm} model identity changed between suites')
            identities[arm] = model
    base, candidate = identities['base'], identities['candidate']
    keys = ('base_model_sha256', 'runtime_sha256', 'evaluation_sha256')
    if (any(not re.fullmatch(r'[a-f0-9]{64}', str(base.get(k))) or base.get(k) != candidate.get(k) for k in keys)
            or base.get('device') != 'cuda' or candidate.get('device') != base['device']
            or type(base.get('resident_layers')) is not int or base['resident_layers'] != candidate.get('resident_layers')
            or base.get('delta_manifest_sha256') is not None
            or not re.fullmatch(r'[a-f0-9]{64}', str(candidate.get('delta_manifest_sha256')))):
        raise ValueError('baseline and candidate model identity differs')
    for suite in SUITES:
        paths[suite] = (records['base'][suite]['result_path'], records['candidate'][suite]['result_path'])
    report = read_comparison(paths)
    report['base_model_sha256'] = base['base_model_sha256']
    report['delta_manifest_sha256'] = candidate['delta_manifest_sha256']
    report['runtime_sha256'] = base['runtime_sha256']
    report['resident_layers'] = base['resident_layers']
    report['device'] = base['device']
    report['evaluation_sha256'] = base['evaluation_sha256']
    report['gbench_runner_sha256'] = runner_sha
    report['environment'] = environment
    report['request_timeout_seconds'] = request_timeout
    report['receipt_paths'] = records
    report['sha256'] = digest(report)
    return report


def validate_acceptance(quality_path, base_model_sha256, delta_manifest_sha256):
    report = json.loads(Path(quality_path).read_text(encoding='utf-8'))
    if report.get('sha256') != digest({k: v for k, v in report.items() if k != 'sha256'}):
        raise ValueError('quality receipt digest differs')
    if (report.get('accepted') is not True or report.get('base_model_sha256') != base_model_sha256
            or report.get('delta_manifest_sha256') != delta_manifest_sha256):
        raise ValueError('quality receipt model or acceptance differs')
    actual = comparison_receipt(report['receipt_paths'])
    if actual != report:
        raise ValueError('quality receipt no longer matches benchmark evidence')
    return report


def main():
    import contextlib
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('serve', 'pipe'):
        launch = sub.add_parser(name)
        launch.add_argument('--model', type=Path, required=True)
        launch.add_argument('--delta', type=Path)
        launch.add_argument('--journal', type=Path, required=True)
        launch.add_argument('--resident-layers', type=int, default=0)
        if name == 'serve':
            launch.add_argument('--port', type=int, default=8080)
    relay = sub.add_parser('relay')
    relay.add_argument('--windows-python', required=True)
    relay.add_argument('--windows-repo', required=True)
    relay.add_argument('--model', required=True)
    relay.add_argument('--delta')
    relay.add_argument('--journal', required=True)
    relay.add_argument('--resident-layers', type=int, default=0)
    relay.add_argument('--identity-file', type=Path, required=True)
    relay.add_argument('--port', type=int, default=8080)
    suite = sub.add_parser('run-suite')
    suite.add_argument('--harness', type=Path, required=True)
    suite.add_argument('--wsl-python', required=True)
    suite.add_argument('--tokenizer', type=Path, required=True)
    suite.add_argument('--identity-file', type=Path, required=True)
    suite.add_argument('--gpqa-csv', type=Path, required=True)
    suite.add_argument('--hf-cache', type=Path, required=True)
    suite.add_argument('--bwrap-bin', required=True)
    suite.add_argument('--docker-bin', required=True)
    suite.add_argument('--docker-host', required=True)
    suite.add_argument('--docker-config', required=True)
    suite.add_argument('--endpoint', default='http://127.0.0.1:8080/v1')
    suite.add_argument('--results', type=Path, required=True)
    suite.add_argument('--suite', choices=SUITES, required=True)
    suite.add_argument('--max-output-tokens', type=int, default=32768)
    suite.add_argument('--request-timeout-seconds', type=int, default=86400)
    suite.add_argument('--limit', type=int)
    compare = sub.add_parser('compare')
    compare.add_argument('--base-dir', type=Path, required=True)
    compare.add_argument('--candidate-dir', type=Path, required=True)
    compare.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action in ('serve', 'pipe'):
        from .runtime import DenseModel
        details = {'base_model_sha256': file_sha256(args.model),
                   'delta_manifest_sha256': file_sha256(args.delta / 'manifest.json') if args.delta else None,
                   'runtime_sha256': file_sha256(Path(__file__).with_name('runtime.py')),
                   'evaluation_sha256': file_sha256(__file__), 'resident_layers': args.resident_layers, 'device': 'cuda'}
        identity = digest(details)
        # JSONL 전송에 모델 초기화와 추론의 출력이 섞이지 않도록 stderr로 보낸다.
        with contextlib.redirect_stdout(sys.stderr):
            model = DenseModel(args.model, delta=args.delta, device='cuda', resident_layers=args.resident_layers)
        service = EvaluationService(model, args.journal, identity, details)
        if args.action == 'pipe':
            output = sys.stdout
            with contextlib.redirect_stdout(sys.stderr):
                serve_pipe(service, sys.stdin, output)
        else:
            create_server(service, port=args.port).serve_forever()
    elif args.action == 'relay':
        command = [args.windows_python, '-X', 'utf8', '-m', 'experiments.dense31b.evaluation', 'pipe',
                   '--model', args.model, '--journal', args.journal, '--resident-layers', str(args.resident_layers)]
        if args.delta:
            command.extend(['--delta', args.delta])
        service = PipeService(command, args.windows_repo)
        atomic_json(args.identity_file, {'identity': service.identity, 'model': service.details})
        try:
            create_server(service, port=args.port).serve_forever()
        finally:
            service.process.terminate()
            service.process.wait()
    elif args.action == 'run-suite':
        run_suite(args.harness, args.wsl_python, args.tokenizer, args.endpoint, args.results, args.suite,
                  identity_file=args.identity_file, gpqa_csv=args.gpqa_csv, hf_cache=args.hf_cache, bwrap_bin=args.bwrap_bin,
                  docker_bin=args.docker_bin, docker_host=args.docker_host, docker_config=args.docker_config,
                  max_output_tokens=args.max_output_tokens, limit=args.limit,
                  request_timeout_seconds=args.request_timeout_seconds)
    else:
        records = {arm: {name: json.loads((directory / f'putare-{name}-run.json').read_text(encoding='utf-8'))
                         for name in SUITES}
                   for arm, directory in (('base', args.base_dir), ('candidate', args.candidate_dir))}
        results = comparison_receipt(records)
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_json(args.output, results)
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
