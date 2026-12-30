"""고정 gBench의 GPQA 입력과 LCB 시나리오를 로컬 실행에 연결한다."""
from __future__ import annotations

import base64
import csv
import io
import json
import os
import pickle
import zlib
import hashlib
from pathlib import Path
import sys

GPQA_SHA256 = '41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305'
GPQA_SOURCE = 'https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv'


def read_gpqa(path, expected_hash=GPQA_SHA256, expected_rows=198):
    path = Path(path)
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected_hash:
        raise ValueError('GPQA source hash differs')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    fields = ('Question', 'Correct Answer', 'Incorrect Answer 1', 'Incorrect Answer 2', 'Incorrect Answer 3')
    if (len(rows) != expected_rows or len({row.get('Question') for row in rows}) != expected_rows
            or any(not str(row.get(field) or '').strip() for row in rows for field in fields)):
        raise ValueError('invalid GPQA rows')
    return rows


def install_gpqa_override(gpqa, gpqa_diamond, path):
    rows = read_gpqa(path)
    original_runner = gpqa_diamond._run_simple_evals_gpqa

    def load(config):
        if config != 'gpqa_diamond':
            raise ValueError('unexpected GPQA variant')
        return rows

    def run(*args, **kwargs):
        result = original_runner(*args, **kwargs)
        result['putare_dataset_source'] = GPQA_SOURCE
        result['putare_dataset_sha256'] = GPQA_SHA256
        return result

    gpqa._load_gpqa_rows = load
    gpqa_diamond._run_simple_evals_gpqa = run



class _StringUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('pickle globals are not supported')


def decode_lcb_tests(raw, field, qid):
    if isinstance(raw, list):
        decoded = raw
    else:
        text = str(raw)
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            try:
                packed = base64.b64decode(text.encode('utf-8'), validate=True)
                unpacked = zlib.decompress(packed)
                value = _StringUnpickler(io.BytesIO(unpacked)).load()
                if not isinstance(value, str):
                    raise ValueError('pickled value must be a string')
                decoded = json.loads(value)
            except Exception as exc:
                raise ValueError(f'invalid {field} for question {qid}') from exc
    if not isinstance(decoded, list) or any(not isinstance(row, dict) for row in decoded):
        raise ValueError(f'invalid {field} for question {qid}')
    return decoded


def install_lcb_override(lcb, datasets):
    original_loader = lcb._load_lcb_samples

    def generation_only(*args, **kwargs):
        original_dataset = datasets.load_dataset

        def load(name, *dataset_args, **dataset_kwargs):
            if name == lcb._LCB_EXEC_REPO:
                return []
            return original_dataset(name, *dataset_args, **dataset_kwargs)

        datasets.load_dataset = load
        try:
            return original_loader(*args, **kwargs)
        finally:
            datasets.load_dataset = original_dataset

    lcb._load_lcb_samples = generation_only
    lcb._decode_test_cases = decode_lcb_tests



def install_mmlu_timeout(module, value):
    timeout = int(value)
    if timeout <= 0:
        raise ValueError('invalid MMLU request timeout')
    module.REQUEST_TIMEOUT_S = float(timeout)


def main():
    if len(sys.argv) < 3:
        raise ValueError('usage: gbench_runner.py SUITE GPQA_CSV [gbench flags]')
    suite, path = sys.argv[1:3]
    if suite == 'gpqa_diamond':
        from gbench.runners.eval_suites import gpqa, gpqa_diamond
        install_gpqa_override(gpqa, gpqa_diamond, path)
    elif suite == 'lcb':
        import datasets
        from gbench.runners.eval_suites import lcb
        install_lcb_override(lcb, datasets)
    elif suite == 'mmlu_pro':
        from gbench.runners.eval_suites import mmlu_pro
        install_mmlu_timeout(mmlu_pro, os.environ.get('PUTARE_MMLU_TIMEOUT_S', '86400'))
    elif suite != 'aime':
        raise ValueError('unknown benchmark')
    from gbench.cli import main as gbench_main
    sys.argv = ['gbench', *sys.argv[3:]]
    return gbench_main()


if __name__ == '__main__':
    sys.exit(main())
