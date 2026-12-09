"""Dataset split validation and bounded JSONL ingestion."""
import hashlib
import json
import unicodedata
from pathlib import Path


def prompt_hash(record):
    prompt = record.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('every record must contain a nonempty prompt')
    normalized = ' '.join(unicodedata.normalize('NFKC', prompt).casefold().split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()


def validate_splits(splits, benchmarks):
    # 2026-11-12: 정규화된 문제 단위로 비교하여 split 및 최종 벤치마크 누출을 막는다.
    seen = {}
    for record in benchmarks:
        seen[prompt_hash(record)] = 'benchmark'
    for split, records in splits.items():
        for record in records:
            key = prompt_hash(record)
            if key in seen:
                raise ValueError(f'prompt overlap: {seen[key]} and {split}')
            seen[key] = split


def read_jsonl(path, limit=None):
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if limit is not None and number > limit:
                break
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f'line {number} must be an object')
            yield record


def iter_source(source, cache_dir=None):
    if 'path' in source:
        yield from read_jsonl(source['path'], source.get('limit'))
        return
    # 2026-11-12: 공개 데이터는 특정 commit과 유한한 표본 수로 고정하고 인증 없이 스트리밍한다.
    import itertools
    import re
    from datasets import load_dataset
    revision = source.get('revision', '')
    limit = source.get('limit')
    if not re.fullmatch(r'[0-9a-f]{40}', revision) or not isinstance(limit, int) or limit <= 0:
        raise ValueError('stream source requires a 40-character commit revision and positive limit')
    kwargs = {'split': source.get('split', 'train'), 'revision': revision, 'streaming': True, 'token': False}
    if cache_dir is not None:
        kwargs['cache_dir'] = str(cache_dir)
    if source.get('name'):
        kwargs['name'] = source['name']
    if source.get('data_files'):
        kwargs['data_files'] = source['data_files']
    offset = source.get('offset', 0)
    if not isinstance(offset, int) or offset < 0:
        raise ValueError('offset must be a nonnegative integer')
    stream = load_dataset(source['repo'], **kwargs)
    for item in itertools.islice(stream, offset, offset + limit):
        yield {'prompt': item[source['prompt_field']], 'answer': item[source['answer_field']]}


def balance_trace_tokens(traces):
    # 2026-11-12: 문맥은 그대로 두고 학습 mask만 잘라 math/code의 유효 토큰 수를 정확히 맞춘다.
    counts = {'math': 0, 'code': 0}
    for trace in traces:
        if trace['domain'] not in counts or len(trace['input_ids']) != len(trace['loss_mask']):
            raise ValueError('invalid trace domain or mask')
        counts[trace['domain']] += sum(bool(v) for v in trace['loss_mask'][1:])
    target = min(counts.values())
    if target == 0:
        raise ValueError('both domains require valid tokens')
    remaining = {'math': target, 'code': target}
    result = []
    for original in traces:
        item = dict(original)
        domain = item['domain']
        mask = [0] * len(item['loss_mask'])
        for i in range(1, len(mask)):
            if original['loss_mask'][i] and remaining[domain]:
                mask[i] = 1
                remaining[domain] -= 1
        item['balance_excluded_mask'] = [int(bool(old) and not bool(new)) for old, new in zip(original['loss_mask'], mask)]
        item['loss_mask'] = mask
        item['balance_excluded_tokens'] = sum(bool(v) for v in original['loss_mask'][1:]) - sum(mask)
        result.append(item)
    return result
