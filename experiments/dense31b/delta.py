"""Immutable per-layer ternary deltas with a hash-verified resume manifest."""

import hashlib
import json
import os
from pathlib import Path
import re
import uuid
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from .quantization import validate_projection


FORMAT = 'putare_dense_ternary_delta_v1'


@contextmanager
def _writer_lock(path):
    with Path(path).open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tensor_sha256(tensor):
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(value.numpy()).cast('B')).hexdigest()


def _hash_valid(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


class DeltaStore:
    def __init__(self, directory, manifest):
        self.directory = Path(directory)
        self.manifest = manifest

    @staticmethod
    def _identity(base, calibration_sha256, settings):
        if not _hash_valid(calibration_sha256) or not isinstance(settings, dict):
            raise ValueError('invalid delta identity')
        # JSON roundtrip fixes the exact value types stored in the manifest.
        settings = json.loads(json.dumps(settings, allow_nan=False, sort_keys=True))
        return {'format': FORMAT, 'base_model_sha256': file_sha256(base),
                'calibration_sha256': calibration_sha256, 'settings': settings}

    @classmethod
    def create(cls, directory, base, calibration_sha256, settings):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        identity = cls._identity(base, calibration_sha256, settings)
        path = directory / 'manifest.json'
        manifest = {**identity, 'layers': {}}
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        return cls(directory, manifest)

    @classmethod
    def open(cls, directory, base, calibration_sha256, settings):
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        expected = cls._identity(base, calibration_sha256, settings)
        if any(manifest.get(key) != value for key, value in expected.items()) or not isinstance(manifest.get('layers'), dict):
            raise ValueError('delta identity differs')
        result = cls(directory, manifest)
        if result.completed_layers != list(range(len(result.completed_layers))):
            raise ValueError('noncontiguous delta layers')
        for layer in result.completed_layers:
            result.load_layer(layer)
        return result

    @property
    def completed_layers(self):
        layers = self.manifest['layers']
        if any(not key.isdecimal() or str(int(key)) != key for key in layers):
            raise ValueError('invalid delta layer id')
        return sorted(int(key) for key in layers)

    def load_layer(self, layer):
        record = self.manifest['layers'][str(layer)]
        filename = record['file']
        if Path(filename).name != filename or not _hash_valid(record['sha256']):
            raise ValueError('invalid delta payload reference')
        path = self.directory / filename
        if file_sha256(path) != record['sha256']:
            raise ValueError('delta payload hash mismatch')
        values = load_file(str(path), device='cpu')
        loaded = {}
        expected_names = set()
        for name, spec in record['tensors'].items():
            fields = []
            for field in ('codes', 'scales', 'signs'):
                key = name + '.' + field
                expected_names.add(key)
                tensor = values[key]
                detail = spec[field]
                if (str(tensor.dtype) != detail['dtype'] or list(tensor.shape) != detail['shape']
                        or tensor_sha256(tensor) != detail['sha256']):
                    raise ValueError('delta tensor hash or metadata mismatch')
                fields.append(tensor)
            validate_projection(*fields, spec['group'])
            loaded[name] = (*fields, spec['group'])
        if set(values) != expected_names:
            raise ValueError('delta tensor inventory differs')
        return loaded

    def write_layer(self, layer, tensors):
        if type(layer) is not int or layer < 0 or not isinstance(tensors, dict) or not tensors:
            raise ValueError('invalid layer payload')
        with _writer_lock(self.directory / '.write.lock'):
            current = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
            if current != self.manifest:
                raise ValueError('delta manifest changed concurrently')
            if str(layer) in current['layers']:
                raise ValueError('delta layer already exists')
            if layer != len(current['layers']):
                raise ValueError('delta layers must be contiguous')
            values, specs = {}, {}
            for name, (codes, scales, signs, group) in sorted(tensors.items()):
                if not isinstance(name, str) or not name:
                    raise ValueError('invalid tensor name')
                validate_projection(codes, scales, signs, group)
                specs[name] = {'group': group}
                for field, tensor in zip(('codes', 'scales', 'signs'), (codes, scales, signs)):
                    tensor = tensor.detach().cpu().contiguous()
                    values[name + '.' + field] = tensor
                    specs[name][field] = {'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
                                          'sha256': tensor_sha256(tensor)}
            temp = self.directory / ('.layer-' + uuid.uuid4().hex + '.tmp')
            save_file(values, str(temp))
            with temp.open('rb+') as stream:
                os.fsync(stream.fileno())
            payload_hash = file_sha256(temp)
            filename = f'layer-{layer:03d}-{payload_hash}.safetensors'
            destination = self.directory / filename
            if destination.exists():
                if file_sha256(destination) != payload_hash:
                    raise ValueError('existing layer payload hash mismatch')
                temp.unlink()
            else:
                temp.rename(destination)
            current['layers'][str(layer)] = {'file': filename, 'sha256': payload_hash, 'tensors': specs}
            temp_manifest = self.directory / ('.manifest-' + uuid.uuid4().hex + '.tmp')
            with temp_manifest.open('x', encoding='utf-8', newline='\n') as stream:
                json.dump(current, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_manifest, self.directory / 'manifest.json')
            self.manifest = current
