"""Colab G4 및 교사 파일 사전 검사."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

MIN_BYTES = 90 * 1024**3

def validate_gpu(smi_name, smi_mib, torch_name, torch_bytes):
    for name in (smi_name, torch_name):
        if 'RTX PRO 6000' not in name.upper() or 'BLACKWELL' not in name.upper():
            raise ValueError(f'지원하지 않는 GPU: {name}')
    if smi_mib * 1024**2 < MIN_BYTES or torch_bytes < MIN_BYTES:
        raise ValueError('전체 약 96 GB GPU 메모리가 필요합니다')

def verify_teacher(directory, expected):
    for name, digest in expected.items():
        path = Path(directory) / name
        if not path.is_file():
            raise ValueError(f'교사 파일 없음: {name}')
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != digest:
            raise ValueError(f'교사 해시 불일치: {name}')

def check_gpu():
    import torch
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    if len(output) != 1 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('단일 CUDA GPU가 필요합니다')
    name, memory = output[0].rsplit(',', 1)
    props = torch.cuda.get_device_properties(0)
    print(f'nvidia-smi: {name.strip()}, {memory.strip()} MiB; torch: {props.name}, {props.total_memory / 1024**3:.2f} GiB', flush=True)
    validate_gpu(name.strip(), int(memory), props.name, props.total_memory)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-dir', type=Path)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    check_gpu()
    if args.teacher_dir:
        if not args.manifest: parser.error('--manifest is required with --teacher-dir')
        verify_teacher(args.teacher_dir, json.loads(args.manifest.read_text(encoding='utf-8')))
        print('교사 SHA-256 검증 완료', flush=True)
