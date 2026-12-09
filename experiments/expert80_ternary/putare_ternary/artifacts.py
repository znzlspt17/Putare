"""Run state and integrity-checked atomic artifacts."""
import hashlib
import json
import os
import shutil
from pathlib import Path


def storage_path(root, config, name):
    """Resolve a fixed ephemeral namespace without following a symlink escape."""
    root = Path(root).resolve()
    local = config.get('local_work_dir')
    if name not in ('download', 'prune', 'cache', 'activation-spool'):
        raise ValueError('unknown storage namespace')
    if not local:
        return root / ('quantize' if name == 'activation-spool' else name)
    raw = Path(local).absolute()
    if any(part.is_symlink() for part in (raw, *raw.parents)):
        raise ValueError('local work directory cannot contain symlinks')
    local = raw.resolve()
    if local == root or local in root.parents or root in local.parents:
        raise ValueError('local work directory must be separate from durable run')
    target = local / name
    if target.is_symlink() or target.resolve().parent != local:
        raise ValueError('local storage namespace escapes work directory')
    return target


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class StorageSpaceError(OSError):
    def __init__(self, context, required_bytes, available_bytes):
        self.context = context
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        super().__init__(f'insufficient space for {context}: required={required_bytes}, available={available_bytes}')


def require_free_space(path, required_bytes, *, context):
    if type(required_bytes) is not int or required_bytes < 0:
        raise ValueError('invalid required storage bytes')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(path).free
    if available < required_bytes:
        raise StorageSpaceError(context, required_bytes, available)


def tensor_payload_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_payload_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_payload_bytes(v) for v in value)
    return 0


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
    partial = path.with_name(path.name + '.partial')
    with partial.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if partial.read_bytes() != payload:
        raise IOError('partial artifact verification failed')
    os.replace(partial, path)
    if path.read_bytes() != payload:
        raise IOError('artifact verification failed')


def run_identity(config):
    package = Path(__file__).resolve().parent
    sources = {p.name: sha256_file(p) for p in sorted(package.glob('*.py'))}
    for relative in ('requirements-linux-cu130.txt', 'provenance/sources.json'):
        path = package.parent / relative
        if path.is_file():
            sources[relative] = sha256_file(path)
    paths = [config.get('mapping_path'), config.get('exclusions_path'), config.get('parent_checkpoint')]
    for specs in config.get('data', {}).values():
        paths.extend(source.get('path') for source in specs)
    inputs = {str(Path(p).resolve()): sha256_file(p) if Path(p).is_file() else None for p in paths if p}
    fixture = config.get('fixture_source_dir')
    if fixture:
        base = Path(fixture)
        for p in sorted(base.iterdir()):
            if p.is_file() and (p.suffix in ('.json', '.safetensors', '.model', '.txt', '.jinja', '.tiktoken') or p.name in ('README.md', 'LICENSE', 'NOTICE')):
                inputs[str(p.resolve())] = sha256_file(p)
    identity = {'config': config, 'sources': sources, 'inputs': inputs}
    canonical = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest(), inputs


class RunState:
    # 2026-11-12: 재개 시 설정과 기존 산출물을 검증해 서로 다른 실행의 결과가 섞이지 않게 한다.
    def __init__(self, root, config):
        self.root = Path(root).resolve()
        self.config = config
        self.local = Path(config['local_work_dir']).absolute() if config.get('local_work_dir') else None
        if self.local:
            storage_path(self.root, config, 'download')
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / 'state.json'
        fingerprint, inputs = run_identity(config)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding='utf-8'))
            if self.state['fingerprint'] != fingerprint:
                if self.state.get('inputs') != inputs:
                    raise ValueError('input file changed: use a new run directory')
                raise ValueError('configuration or source changed: use a new run directory')
        else:
            self.state = {'fingerprint': fingerprint, 'inputs': inputs, 'stages': {}}
            atomic_write_json(self.path, self.state)

    def complete(self, stage, paths):
        artifacts = {}
        for path in paths:
            path = Path(path).resolve()
            if self.local and stage in ('download', 'prune') and path.is_relative_to(storage_path(self.root, self.config, stage)):
                base = storage_path(self.root, self.config, stage)
                relative = '@local/' + stage + '/' + path.relative_to(base).as_posix()
            else:
                relative = path.relative_to(self.root).as_posix()
            artifacts[relative] = sha256_file(path)
        prior = self.state['stages'].get(stage)
        if prior is not None and prior != artifacts:
            # 2026-11-13: E80 shard 이름은 매 생성마다 UUID가 달라서 tensor 해시로 정체성을 검증한다.
            if self.local and stage == 'prune':
                manifest = json.loads((storage_path(self.root, self.config, 'prune') / 'pruning-manifest.json').read_text(encoding='utf-8'))
                semantic = {k: v for k, v in manifest.items() if k != 'resumed_tensors'}
                if semantic != self.state.get('local_prune_semantic'):
                    raise ValueError('rehydrated artifact semantic mismatch: prune')
            else:
                raise ValueError(f'rehydrated artifact hash mismatch: {stage}')
        if self.local and stage == 'prune':
            manifest = json.loads((storage_path(self.root, self.config, 'prune') / 'pruning-manifest.json').read_text(encoding='utf-8'))
            semantic = {k: v for k, v in manifest.items() if k != 'resumed_tensors'}
            previous = self.state.get('local_prune_semantic')
            if previous is not None and previous != semantic:
                raise ValueError('rehydrated artifact semantic mismatch: prune')
            self.state['local_prune_semantic'] = semantic
        self.state['stages'][stage] = artifacts
        atomic_write_json(self.path, self.state)

    def is_complete(self, stage):
        artifacts = self.state['stages'].get(stage)
        if artifacts is None:
            return False
        missing = False
        for relative, expected in artifacts.items():
            if relative.startswith('@local/'):
                parts = relative.split('/')
                if not self.local or len(parts) < 3 or parts[1] != stage or stage not in ('download', 'prune'):
                    raise ValueError('invalid local artifact namespace')
                base = storage_path(self.root, self.config, stage)
                path = (base / Path(*parts[2:])).resolve()
                path.relative_to(base)
                if not path.is_file():
                    missing = True
                    continue
            else:
                path = (self.root / relative).resolve()
                path.relative_to(self.root)
            if not path.is_file() or sha256_file(path) != expected:
                raise ValueError(f'artifact hash mismatch: {relative}')
        return not missing


def atomic_torch_save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 예상한 텐서 바이트와 직렬화 여유를 실제 쓰기 직전에 확인한다.
    require_free_space(path.parent, tensor_payload_bytes(value) + 2 * 1024 * 1024, context='atomic torch artifact')
    partial = path.with_name(path.name + '.partial')
    with partial.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    expected = sha256_file(partial)
    os.replace(partial, path)
    if sha256_file(path) != expected:
        raise IOError('artifact verification failed')
