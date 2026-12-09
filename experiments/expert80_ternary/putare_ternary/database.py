"""Drive 산출물과 실험 메타데이터를 PostgreSQL에 재시도 가능하게 반영한다."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


_DDL = (
    'CREATE SCHEMA IF NOT EXISTS putare_experiments',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.runs (
        run_key text PRIMARY KEY, fingerprint text NOT NULL, run_dir text NOT NULL,
        config jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now())''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.stages (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key),
        stage text NOT NULL, status text NOT NULL, updated_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (run_key, stage))''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.artifacts (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key),
        stage text NOT NULL, path text NOT NULL, sha256 text NOT NULL,
        PRIMARY KEY (run_key, stage, path))''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.traces (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key),
        trace_id text NOT NULL, split text NOT NULL, path text NOT NULL,
        sha256 text NOT NULL, accepted boolean, reasons jsonb NOT NULL,
        metadata jsonb NOT NULL, PRIMARY KEY (run_key, trace_id))''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.trace_results (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key), trace_id text NOT NULL,
        question text, question_utf8 bytea, reference_answer text, reference_answer_utf8 bytea,
        response_text text, response_utf8 bytea, PRIMARY KEY (run_key, trace_id))''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.dataset_rows (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key), split text NOT NULL,
        row_index integer NOT NULL, domain text NOT NULL, question text, question_utf8 bytea,
        reference_answer text, reference_answer_utf8 bytea, source_sha256 text NOT NULL,
        PRIMARY KEY (run_key, split, row_index))''',
    '''CREATE TABLE IF NOT EXISTS putare_experiments.metrics (
        run_key text NOT NULL REFERENCES putare_experiments.runs(run_key),
        path text NOT NULL, record_index integer NOT NULL, payload jsonb NOT NULL,
        PRIMARY KEY (run_key, path, record_index))''',
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _safe_config(config):
    # 2026-11-13: 인증 관련 설정이나 임의 필드는 DB에 복제하지 않는다.
    scalars = ('base_repo', 'base_revision', 'device', 'context_policy', 'generation_policy',
               'distillation_method', 'seed', 'topk', 'epochs', 'rounds', 'lm_head_token_chunk_size')
    result = {key: config[key] for key in scalars if key in config}
    nested = {
        'teacher_generation': ('enable_thinking', 'do_sample', 'temperature', 'top_p', 'top_k', 'seed'),
        'trace_quality': ('version', 'min_line_chars', 'min_consecutive_lines', 'require_eos'),
        'quantization': ('block_size', 'group_size', 'damp', 'seed'),
        'dust_recipe': ('draws', 'nrep', 'sigma', 'lr', 'momentum'),
    }
    for key, fields in nested.items():
        value = config.get(key)
        if isinstance(value, dict):
            result[key] = {field: value[field] for field in fields if field in value}
    return result


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _text_or_bytes(value):
    if not isinstance(value, str):
        raise ValueError('trace content must be text')
    # 2026-11-13: PostgreSQL TEXT는 NUL을 허용하지 않으므로 원본을 UTF-8 BYTEA로 보존한다.
    return (None, value.encode('utf-8')) if '\0' in value else (value, None)


def _trace_results(root, config, state):
    # 2026-11-13: compact 학습 인덱스가 아닌 원본 trace_id와 data 스냅샷 해시로 정답을 연결한다.
    from .artifacts import sha256_file, storage_path
    from .generation import trace_fingerprint, item_seed, source_row_fingerprint
    directory = root/'traces'
    progress_path = directory/'progress.json'
    if not progress_path.is_file():
        # 2026-11-13: 완료 기록이나 raw가 남았는데 manifest가 없으면 누락을 성공으로 표시하지 않는다.
        has_completed = 'traces' in state.get('stages', {})
        has_evidence = ((directory/'quality-report.json').exists()
                        or any(directory.glob('train-*.json'))
                        or any(directory.glob('calibration-*.json')))
        if has_completed or has_evidence:
            raise ValueError('trace progress missing despite trace artifacts')
        return
    completed_artifacts = state.get('stages', {}).get('traces', {})
    for relative, label in (('traces/progress.json', 'trace progress'),
                            ('traces/quality-report.json', 'quality report')):
        if relative in completed_artifacts and sha256_file(root/relative) != completed_artifacts[relative]:
            raise ValueError(label + ' hash mismatch')
    progress = _read_json(progress_path)
    report_path = directory/'quality-report.json'
    quality = _read_json(report_path).get('records', []) if report_path.is_file() else []
    by_name = {record['trace_id']: record for record in quality}
    if len(by_name) != len(quality) or not set(by_name).issubset(progress):
        raise ValueError('quality report does not match trace progress')
    sources = {}
    tokenizer = None
    for name, digest in sorted(progress.items()):
        match = re.fullmatch(r'(train|calibration)-([0-9]{6})\.json', name)
        if not match:
            raise ValueError('invalid trace id')
        split, number = match[1], int(match[2])
        source_path = root/'data'/f'{split}.json'
        if split not in sources:
            expected = state.get('stages', {}).get('data', {}).get(f'data/{split}.json')
            if not expected or sha256_file(source_path) != expected:
                raise ValueError('source data hash mismatch')
            sources[split] = _read_json(source_path)
        if number >= len(sources[split]):
            raise ValueError('trace source index mismatch')
        row = sources[split][number]
        raw_path = directory/name
        if sha256_file(raw_path) != digest:
            raise ValueError('trace raw hash mismatch')
        completed = state.get('stages', {}).get('traces', {})
        if f'traces/{name}' in completed and completed[f'traces/{name}'] != digest:
            raise ValueError('completed trace hash mismatch')
        raw = _read_json(raw_path)
        if raw.get('trace_id') != name or raw.get('domain') != row.get('domain'):
            raise ValueError('trace source id or domain mismatch')
        expected_fp = trace_fingerprint(config['teacher_generation'], config['trace_quality'], row['prompt'], split, number)
        expected_seed = item_seed(config['teacher_generation']['seed'], split, number)
        if raw.get('generation_fingerprint') != expected_fp or raw.get('generation_seed') != expected_seed:
            raise ValueError('trace source fingerprint mismatch')
        if 'source_row_sha256' in raw and raw['source_row_sha256'] != source_row_fingerprint(row):
            raise ValueError('trace source row hash mismatch')
        text = raw.get('response_text')
        if text is None:
            # 2026-11-13: 과거 token-only 원본은 고정된 로컬 토크나이저가 있을 때만 복원한다.
            if tokenizer is None:
                from transformers import AutoTokenizer
                try:
                    tokenizer = AutoTokenizer.from_pretrained(storage_path(root, config, 'download'), local_files_only=True, token=False)
                except Exception:
                    raise ValueError('local tokenizer required for token-only trace') from None
            text = tokenizer.decode(raw['input_ids'][raw['prompt_tokens']:], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False)
        record = by_name.get(name, {'trace_id': name, 'split': split, 'sha256': digest,
                                    'accepted': None, 'reasons': ['quality_pending']})
        if record['split'] != split or record['sha256'] != digest:
            raise ValueError('trace quality hash or split mismatch')
        if record['accepted'] not in (None, True, False) or not isinstance(record['reasons'], list):
            raise ValueError('invalid quality status')
        yield name, row, text, record


def synchronize(run_dir, stage, *, environ=None, connect=None):
    # 2026-11-13: 필수 환경변수의 공백 여부만 확인하고 값을 기록하지 않는다.
    env = os.environ if environ is None else environ
    missing = [key for key in ('PGHOST', 'PGDATABASE', 'PGUSER', 'PGPASSWORD') if not env.get(key)]
    if missing:
        raise ValueError('missing database environment variables: ' + ', '.join(missing))
    if not re.fullmatch(r'[a-z][a-z0-9-]*', stage):
        raise ValueError('invalid stage')
    if connect is None:
        import psycopg
        connect = psycopg.connect
    options = {'connect_timeout': 10}
    if 'PGSSLMODE' not in env:
        options['sslmode'] = 'require'
    root = Path(run_dir).resolve()
    if stage != 'setup':
        original_config = _read_json(root/'config.json')
        config = _safe_config(original_config)
        state = _read_json(root/'state.json')
        fingerprint = state['fingerprint']
        if not isinstance(fingerprint, str) or not re.fullmatch('[a-f0-9]{64}', fingerprint):
            raise ValueError('invalid run fingerprint')
        run_key = hashlib.sha256((fingerprint + '\n' + root.as_posix()).encode()).hexdigest()
    # 2026-11-13: 상태와 행 전체를 단일 트랜잭션으로 기록해 중복 실행을 안전하게 만든다.
    with connect(**options) as connection:
        with connection.cursor() as cursor:
            # 2026-11-13: 접근 불가 서버나 잠긴 테이블이 셀을 무기한 점유하지 않게 한다.
            cursor.execute('SET LOCAL statement_timeout = 30000')
            for sql in _DDL:
                cursor.execute(sql)
            if stage == 'setup':
                return
            cursor.execute('''INSERT INTO putare_experiments.runs (run_key, fingerprint, run_dir, config)
                VALUES (%s,%s,%s,%s::jsonb) ON CONFLICT (run_key) DO UPDATE SET
                config=EXCLUDED.config, updated_at=now()''', (run_key, fingerprint, root.as_posix(), _json(config)))
            completed = stage in state.get('stages', {})
            cursor.execute('''INSERT INTO putare_experiments.stages (run_key, stage, status) VALUES (%s,%s,%s)
                ON CONFLICT (run_key,stage) DO UPDATE SET status=EXCLUDED.status, updated_at=now()''',
                (run_key, stage, 'completed' if completed else 'not_completed'))
            for path, digest in state.get('stages', {}).get(stage, {}).items():
                if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest):
                    raise ValueError('invalid artifact hash')
                cursor.execute('''INSERT INTO putare_experiments.artifacts (run_key,stage,path,sha256)
                    VALUES (%s,%s,%s,%s) ON CONFLICT (run_key,stage,path) DO UPDATE SET sha256=EXCLUDED.sha256''',
                    (run_key, stage, path, digest))
            if stage == 'data':
                from .artifacts import sha256_file
                expected_splits = {f'data/{name}.json' for name in ('train', 'calibration', 'dev', 'final')}
                if completed and not expected_splits.issubset(state['stages']['data']):
                    raise ValueError('completed data split artifacts missing')
                for split in ('train', 'calibration', 'dev', 'final'):
                    relative = f'data/{split}.json'
                    digest = state.get('stages', {}).get('data', {}).get(relative)
                    if not digest:
                        continue
                    path = root/relative
                    if sha256_file(path) != digest:
                        raise ValueError('source data hash mismatch')
                    for index, row in enumerate(_read_json(path)):
                        if row.get('domain') not in ('math', 'code'):
                            raise ValueError('invalid data domain')
                        cursor.execute('''INSERT INTO putare_experiments.dataset_rows
                            (run_key,split,row_index,domain,question,question_utf8,reference_answer,reference_answer_utf8,source_sha256)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_key,split,row_index) DO UPDATE SET
                            domain=EXCLUDED.domain,question=EXCLUDED.question,question_utf8=EXCLUDED.question_utf8,
                            reference_answer=EXCLUDED.reference_answer,reference_answer_utf8=EXCLUDED.reference_answer_utf8,
                            source_sha256=EXCLUDED.source_sha256''',
                            (run_key,split,index,row['domain'],*_text_or_bytes(row['prompt']),*_text_or_bytes(row['answer']),digest))
            if stage == 'traces':
                for name, row, text, record in _trace_results(root, original_config, state):
                    metadata = {key: record[key] for key in ('generation_fingerprint', 'generation_seed',
                                'generated_tokens', 'stop_reason', 'max_consecutive_lines', 'consolidated_index') if key in record}
                    cursor.execute('''INSERT INTO putare_experiments.traces
                        (run_key,trace_id,split,path,sha256,accepted,reasons,metadata)
                        VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)
                        ON CONFLICT (run_key,trace_id) DO UPDATE SET sha256=EXCLUDED.sha256,
                        accepted=EXCLUDED.accepted,reasons=EXCLUDED.reasons,metadata=EXCLUDED.metadata''',
                        (run_key, name, record['split'], 'traces/'+name, record['sha256'],
                         record['accepted'], _json(record['reasons']), _json(metadata)))
                    cursor.execute('''INSERT INTO putare_experiments.trace_results
                        (run_key,trace_id,question,question_utf8,reference_answer,reference_answer_utf8,response_text,response_utf8)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_key,trace_id) DO UPDATE SET
                        question=EXCLUDED.question,question_utf8=EXCLUDED.question_utf8,
                        reference_answer=EXCLUDED.reference_answer,reference_answer_utf8=EXCLUDED.reference_answer_utf8,
                        response_text=EXCLUDED.response_text,response_utf8=EXCLUDED.response_utf8''',
                        (run_key, name, *_text_or_bytes(row['prompt']), *_text_or_bytes(row['answer']), *_text_or_bytes(text)))
            metrics = {'evaluate': ('evaluate/metrics.json',),
                       'distill': ('distill/progress.json', 'distill/curve.jsonl'),
                       'export': ('export-evaluation/metrics.json', 'export-evaluation/selection.json'),
                       'verify': ('verify/report.json',)}
            for relative in metrics.get(stage, ()):
                path = root/relative
                if not path.is_file():
                    continue
                if path.suffix == '.jsonl':
                    with path.open(encoding='utf-8') as stream:
                        records = [json.loads(line) for line in stream if line.strip()]
                else:
                    records = [_read_json(path)]
                for index, payload in enumerate(records):
                    cursor.execute('''INSERT INTO putare_experiments.metrics (run_key,path,record_index,payload)
                        VALUES (%s,%s,%s,%s::jsonb) ON CONFLICT (run_key,path,record_index)
                        DO UPDATE SET payload=EXCLUDED.payload''', (run_key, relative, index, _json(payload)))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Synchronize experiment metadata to PostgreSQL')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--stage', required=True)
    args = parser.parse_args(argv)
    try:
        synchronize(args.run_dir, args.stage)
    except Exception as exc:
        # 2026-11-13: 드라이버 오류에 접속 정보가 포함될 수 있으므로 예외 문자열을 출력하지 않는다.
        print('PostgreSQL synchronization failed (' + type(exc).__name__ + '); Drive artifacts remain intact.', file=sys.stderr)
        return 1
    print('PostgreSQL synchronization completed: ' + args.stage)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
