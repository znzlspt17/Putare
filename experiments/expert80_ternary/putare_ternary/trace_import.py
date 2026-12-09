"""Explicitly import integrity-checked traces from the pinned EOS release."""
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

from .artifacts import RunState, atomic_write_json, sha256_file

PINNED_SOURCE_SHA256 = '2990ff3561ca4afea8257e07610d2b93addafd407c834ef7bcbd2dd4da864374'


def _verify_inputs(config, old_inputs, new_inputs, archive):
    # 2026-11-13: 소스 디렉터리가 달라도 archive에 고정된 상대 입력만 동일하게 취급한다.
    refs = [config.get('mapping_path'), config.get('exclusions_path'), config.get('parent_checkpoint')]
    for specs in config.get('data', {}).values():
        refs.extend(item.get('path') for item in specs)
    if config.get('fixture_source_dir'):
        raise ValueError('fixture inputs cannot be imported')
    old_used, new_used = set(), set()
    for ref in filter(None, refs):
        normalized = str(ref).replace('\\', '/')
        def select(items):
            matches = [key for key in items if key.replace('\\', '/') == normalized or key.replace('\\', '/').endswith('/' + normalized)]
            if len(matches) != 1:
                raise ValueError('ambiguous input fingerprint')
            return matches[0]
        old_key, new_key = select(old_inputs), select(new_inputs)
        expected = old_inputs[old_key]
        if expected is None or new_inputs[new_key] != expected:
            raise ValueError('input fingerprint mismatch')
        if normalized in archive.namelist() and not Path(ref).is_absolute():
            if hashlib.sha256(archive.read(normalized)).hexdigest() != expected:
                raise ValueError('archived input hash mismatch')
        elif old_key != new_key or not Path(old_key).is_file() or sha256_file(old_key) != expected:
            raise ValueError('previous input hash mismatch')
        old_used.add(old_key); new_used.add(new_key)
    if old_used != set(old_inputs) or new_used != set(new_inputs):
        raise ValueError('unexpected input fingerprint')


def import_previous_traces(previous_run, new_run, config, source_zip):
    # 2026-11-13: 이전 state를 변경하지 않고 고정 소스와 입력 및 산출물의 일치가 확인된 항목만 복사한다.
    old_raw, new_raw = Path(previous_run).absolute(), Path(new_run).absolute()
    if any(p.is_symlink() for root in (old_raw, new_raw) for p in (root, *root.parents)):
        raise ValueError('run path contains symlink')
    old, new = old_raw.resolve(), new_raw.resolve()
    if old == new or old in new.parents or new in old.parents:
        raise ValueError('previous and new run must be separate')
    if sha256_file(source_zip) != PINNED_SOURCE_SHA256:
        raise ValueError('previous source archive hash mismatch')
    if any((old / name).is_symlink() for name in ('config.json', 'state.json')):
        raise ValueError('previous metadata symlink')
    old_config = json.loads((old / 'config.json').read_text(encoding='utf-8'))
    old_state = json.loads((old / 'state.json').read_text(encoding='utf-8'))
    old_semantic = {k: v for k, v in old_config.items() if k != 'local_work_dir'}
    new_semantic = {k: v for k, v in config.items() if k != 'local_work_dir'}
    if old_semantic != new_semantic:
        raise ValueError('previous configuration mismatch')
    inputs = old_state.get('inputs')
    if not isinstance(inputs, dict):
        raise ValueError('previous input fingerprint missing')
    with zipfile.ZipFile(source_zip) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('duplicate archive member')
        sources = {Path(name).name: hashlib.sha256(archive.read(name)).hexdigest() for name in names
                   if name.startswith('putare_ternary/') and name.count('/') == 1 and name.endswith('.py')}
        for name in ('requirements-linux-cu130.txt', 'provenance/sources.json'):
            if name in names:
                sources[name] = hashlib.sha256(archive.read(name)).hexdigest()
    identity = {'config': old_config, 'sources': sources, 'inputs': inputs}
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if hashlib.sha256(canonical).hexdigest() != old_state.get('fingerprint'):
        raise ValueError('previous run fingerprint mismatch')
    state = RunState(new, config)
    if not state.is_complete('data') or not state.is_complete('prune'):
        raise ValueError('new data and prune must be complete')
    with zipfile.ZipFile(source_zip) as archive:
        _verify_inputs(old_config, inputs, state.state.get('inputs', {}), archive)
    old_stages = old_state.get('stages', {})
    if 'prune' not in old_stages or not old_state.get('local_prune_semantic') or old_state['local_prune_semantic'] != state.state.get('local_prune_semantic'):
        raise ValueError('previous prune semantic mismatch')
    old_data = old_stages.get('data')
    if not isinstance(old_data, dict) or old_data != state.state['stages']['data']:
        raise ValueError('previous data fingerprint mismatch')
    for relative, expected in old_data.items():
        unresolved = old / relative
        if any(p.is_symlink() for p in (unresolved, *unresolved.parents) if p != old.parent):
            raise ValueError('previous data symlink')
        path = unresolved.resolve()
        if not path.is_relative_to(old / 'data') or not path.is_file() or sha256_file(path) != expected:
            raise ValueError('previous data hash mismatch')
    if (old / 'traces').is_symlink() or (new / 'traces').is_symlink():
        raise ValueError('trace directory symlink')
    progress_path = old / 'traces' / 'progress.json'
    if progress_path.is_symlink():
        raise ValueError('progress symlink')
    progress = json.loads(progress_path.read_text(encoding='utf-8'))
    if not isinstance(progress, dict):
        raise ValueError('invalid previous trace progress')
    rows = {split: json.loads((new / 'data' / f'{split}.json').read_text(encoding='utf-8')) for split in ('train', 'calibration')}
    validated = []
    for name, expected in progress.items():
        match = re.fullmatch(r'(train|calibration)-(\d{6})\.json', name)
        if not match or not isinstance(expected, str):
            raise ValueError('invalid trace progress entry')
        split, index = match.group(1), int(match.group(2))
        path = old / 'traces' / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError('previous trace hash mismatch')
        if index >= len(rows[split]):
            raise ValueError('trace index outside data')
        raw = path.read_bytes()
        trace = json.loads(raw)
        if trace.get('trace_id') != name or trace.get('domain') != rows[split][index]['domain']:
            raise ValueError('trace identity mismatch')
        validated.append((name, expected, raw))
    destination = new / 'traces'
    existing_path = destination / 'progress.json'
    if existing_path.is_symlink() or (new / 'trace-import.json').is_symlink():
        raise ValueError('destination metadata symlink')
    existing = json.loads(existing_path.read_text(encoding='utf-8')) if existing_path.exists() else {}
    if not isinstance(existing, dict):
        raise ValueError('invalid destination progress')
    for name, expected in existing.items():
        if not re.fullmatch(r'(train|calibration)-\d{6}\.json', name) or not isinstance(expected, str):
            raise ValueError('invalid destination progress entry')
        path = destination / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise ValueError('destination progress hash mismatch')
    for name, expected, raw in validated:
        path = destination / name
        if path.is_symlink() or path.exists() and (not path.is_file() or sha256_file(path) != expected):
            raise ValueError('destination trace hash mismatch')
        if name in existing and existing[name] != expected:
            raise ValueError('destination progress hash mismatch')
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected, raw in validated:
        path = destination / name
        if not path.exists():
            # 2026-11-13: 중단된 복사가 완료 항목으로 보이지 않도록 검증 후 원자적으로 설치한다.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination, prefix='.trace-import-', suffix='.partial', delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                if sha256_file(temporary) != expected:
                    raise IOError('imported trace hash mismatch')
                os.replace(temporary, path)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        existing[name] = expected
        atomic_write_json(existing_path, existing)
    atomic_write_json(new / 'trace-import.json', {'previous_run': str(old), 'old_fingerprint': old_state['fingerprint'],
        'new_fingerprint': state.state['fingerprint'], 'source_sha256': PINNED_SOURCE_SHA256,
        'previous_progress_sha256': sha256_file(progress_path), 'trace_hashes': {name: expected for name, expected, _ in validated},
        'count': len(validated), 'incomplete_policy': 'restart_item_from_beginning',
        'progress_authentication': 'previous_progress_has_no_independent_hash'})
    return len(validated)
