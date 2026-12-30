"""품질 통과 델타와 대기 중인 GGUF의 동일성을 검증하고 승격한다."""
import hashlib
import json
import os
from pathlib import Path

import torch

from .gguf import sha256
from .runtime import DenseModel


def _arm(path, delta, jobs, device, resident_layers):
    model = DenseModel(path, delta=delta, device=device, resident_layers=resident_layers, load_tokenizer=False)
    records = []
    try:
        with torch.inference_mode():
            for job in jobs:
                inputs = torch.tensor([job['input_ids']], dtype=torch.long, device=model.device)
                output = model.model(input_ids=inputs, use_cache=True, logits_to_keep=1)
                hashes, tokens = [], []
                for step in range(9):
                    logits = output.logits[0, -1].float().contiguous().cpu()
                    if step in (0, 1, 4, 8):
                        hashes.append(hashlib.sha256(logits.numpy().tobytes()).hexdigest())
                    if step == 8:
                        break
                    token = int(logits.argmax())
                    tokens.append(token)
                    output = model.model(input_ids=torch.tensor([[token]], device=model.device),
                                         past_key_values=output.past_key_values,
                                         use_cache=True, logits_to_keep=1)
                records.append({'id': job['id'], 'prompt_tokens': len(job['input_ids']),
                                'logits_sha256': hashes, 'generated_tokens': tokens})
                del output, inputs, logits
    finally:
        model.close()
    return records


def verify_pending(base, delta, pending, fixture, receipt, *, quality, device='cuda'):
    from .evaluation import validate_acceptance
    base, delta, pending, fixture, receipt = map(Path, (base, delta, pending, fixture, receipt))
    if pending.suffix != '.pending' or receipt.exists():
        raise ValueError('invalid pending model or receipt destination')
    jobs = json.loads(fixture.read_text(encoding='utf-8'))
    if (not isinstance(jobs, list) or len(jobs) < 2
            or any(not isinstance(job, dict) or not isinstance(job.get('id'), str)
                   or not isinstance(job.get('input_ids'), list) or not job['input_ids']
                   or any(type(token) is not int or token < 0 for token in job['input_ids']) for job in jobs)
            or len({job['id'] for job in jobs}) != len(jobs)
            or not any(len(job['input_ids']) > 1024 for job in jobs)
            or not any(len(job['input_ids']) <= 128 for job in jobs)):
        raise ValueError('fixture must include distinct short and >1024 token inputs')
    pins = {'base_model_sha256': sha256(base), 'delta_manifest_sha256': sha256(delta / 'manifest.json'),
            'pending_model_sha256': sha256(pending), 'fixture_sha256': sha256(fixture),
            'runtime_sha256': sha256(Path(__file__).with_name('runtime.py'))}
    approved = validate_acceptance(quality, pins['base_model_sha256'], pins['delta_manifest_sha256'])
    if approved.get('runtime_sha256') != pins['runtime_sha256'] or device != approved.get('device'):
        raise ValueError('quality runtime or device differs')
    resident_layers = approved['resident_layers']
    expected = _arm(base, delta, jobs, device, resident_layers)
    actual = _arm(pending, None, jobs, device, resident_layers)
    if actual != expected:
        raise ValueError('overlay and physical logits or token output differ')
    if (pins['base_model_sha256'] != sha256(base) or pins['pending_model_sha256'] != sha256(pending)
            or pins['delta_manifest_sha256'] != sha256(delta / 'manifest.json')):
        raise ValueError('model identity changed during parity validation')
    result = {**pins, 'status': 'exact', 'device': device, 'resident_layers': resident_layers, 'rows': actual}
    with receipt.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return result


def publish_pending(base, delta, pending, quality, parity, destination):
    from .evaluation import validate_acceptance

    base, delta, pending, parity, destination = map(Path, (base, delta, pending, parity, destination))
    if pending.suffix != '.pending' or destination.exists() or destination.parent.resolve() != pending.parent.resolve():
        raise ValueError('publication requires a pending model and new destination in the same directory')
    pins = {'base_model_sha256': sha256(base), 'delta_manifest_sha256': sha256(delta / 'manifest.json'),
            'pending_model_sha256': sha256(pending), 'runtime_sha256': sha256(Path(__file__).with_name('runtime.py'))}
    approved = validate_acceptance(quality, pins['base_model_sha256'], pins['delta_manifest_sha256'])
    proof = json.loads(parity.read_text(encoding='utf-8'))
    if (proof.get('status') != 'exact' or any(proof.get(key) != value for key, value in pins.items())
            or approved.get('runtime_sha256') != pins['runtime_sha256']
            or proof.get('device') != approved.get('device')
            or proof.get('resident_layers') != approved.get('resident_layers')):
        raise ValueError('parity receipt does not match model or runtime')
    rows = proof.get('rows', [])
    if (not any(row.get('prompt_tokens', 0) > 1024 for row in rows)
            or not any(row.get('prompt_tokens', 0) <= 128 for row in rows)
            or any(len(row.get('logits_sha256', [])) != 4 or len(row.get('generated_tokens', [])) != 8 for row in rows)):
        raise ValueError('parity receipt does not cover required positions')
    os.link(pending, destination)
    pending.unlink()
    return {'path': str(destination), 'sha256': pins['pending_model_sha256']}
