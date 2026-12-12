"""18번 노트북과 재현 가능한 실행 소스 ZIP을 생성한다."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'experiments' / 'expert80_ternary'
ARTIFACTS = Path('D:/Repos/putare-ternary-gguf/model-artifacts')
OUT = ROOT / 'ipynb'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def build(artifacts_root=None):
    artifacts_root = Path(artifacts_root) if artifacts_root is not None else ARTIFACTS
    files = {name: (HERE / name).read_bytes() for name in (
        'run.py', 'quant.py', 'gptq_format.py', 'data_eval.py', 'dust_distill.py', 'grader.py', 'preflight.py',
        'reference_dispatch.py', 'reference_inference.py', 'reference_probe.py',
        'packed_hip.py', 'packed_hip.hip', 'expert_packed_hip.py', 'dust_depth_grouped.py', 'evaluation205.py',
    )}
    for path in sorted((LEGACY / 'putare_ternary').glob('*.py')):
        files['putare_ternary/' + path.name] = path.read_bytes()
    files['assets/config.json'] = (LEGACY / 'config.example.json').read_bytes()
    dev = (artifacts_root / 'rust-native-validation/desktop-full-and-long-quality-cases.json').read_bytes()
    if len(json.loads(dev)) != 24: raise ValueError('dev fixture must have 24 cases')
    files['assets/dev.json'] = dev
    manifest = json.loads((artifacts_root / 'gguf/manifest.json').read_text(encoding='utf-8'))['source_sha256']
    files['assets/teacher-sha256.json'] = (json.dumps(manifest, sort_keys=True, indent=2) + '\n').encode()
    exported = json.loads((artifacts_root / 'hf17/export-manifest.json').read_text(encoding='utf-8'))['files']
    code = {k: v for k, v in exported.items() if '/' not in k and k.endswith('.py')}
    files['assets/teacher-code-sha256.json'] = (json.dumps(code, sort_keys=True, indent=2) + '\n').encode()
    files['requirements-linux-cu130.txt'] = (LEGACY / 'requirements-linux-cu130.txt').read_bytes()
    files['requirements-wasmtime.txt'] = b'wasmtime==51.0.0 --hash=sha256:cb4a48bae3de3c0ca99a67e05debbe4bfe48bea7f25ac71ee42fb3fd681ef93c\n'
    files['SOURCE-MANIFEST.json'] = (json.dumps({k: digest(v) for k, v in sorted(files.items())}, sort_keys=True, indent=2) + '\n').encode()
    outzip = OUT / '18_full_ternary_g4_source.zip'
    with zipfile.ZipFile(outzip, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, data)
    sha = digest(outzip.read_bytes())
    cells = []
    def cell(kind, source):
        c = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
        if kind == 'code': c.update(execution_count=None, outputs=[])
        cells.append(c)
    cell('markdown', '# 18 전문가 외 가중치 3진 보정과 Dust 증류\n\nColab에서 런타임 2026.07과 전체 VRAM을 제공하는 G4를 선택하세요. Putare 17의 routed expert 코드와 스케일을 고정하고 Thinking ON 교사 응답을 생성해 보정합니다. Google 권장 샘플링은 temperature 1.0, top_p 0.95, top_k 64입니다. 기본 설정은 1회 Dust 업데이트를 실행합니다.\n')
    cell('code', '''# 사용자 설정
RUN_ID = "full-ternary-gptq-v3-001"
SOURCE_ZIP = "/content/drive/MyDrive/Putare/full-ternary-g4/18_full_ternary_g4_source.zip"
TEACHER_DIR = "/content/drive/MyDrive/Putare/experiments/11-e80-ternary/e80-thinking-20261113-001/run/export"
EVALUATION_DATA_ZIP = "/content/drive/MyDrive/Putare/lcb175-shared-runtime/putare09-data-0a3dd9112ddf.zip"
MODE = "pilot"  # "pilot": 전체 보정과 Dust 1회, "full": 전체 실험
''')
    cell('code', '''# GPU 검사: 환경 설치 또는 학습 전에 중단
import subprocess, torch
rows = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
if len(rows) != 1 or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("단일 CUDA GPU가 필요합니다")
name, mib = rows[0].rsplit(",", 1)
p = torch.cuda.get_device_properties(0)
print(f"nvidia-smi: {name.strip()}, {mib.strip()} MiB; torch: {p.name}, {p.total_memory / 1024**3:.2f} GiB", flush=True)
if any("RTX PRO 6000" not in n.upper() or "BLACKWELL" not in n.upper() for n in (name, p.name)) or int(mib) * 1024**2 < 90 * 1024**3 or p.total_memory < 90 * 1024**3:
    raise RuntimeError("전체 메모리의 RTX PRO 6000 Blackwell G4가 필요합니다")
print("G4 GPU 사전 검사 통과", flush=True)
''')
    cell('code', f'''# Drive, 소스, 격리 Python 환경 준비
from google.colab import drive
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, urllib.request, zipfile
assert RUN_ID and RUN_ID not in (".", "..") and all(c.isalnum() or c in "-_" for c in RUN_ID)
assert MODE in ("pilot", "full")
drive.mount("/content/drive")
base = Path("/content/putare18") / RUN_ID
run_dir = Path("/content/drive/MyDrive/Putare/full-ternary-g4") / RUN_ID
source = base / "source"
venv = base / "venv"
python = venv / "bin/python"
base.mkdir(parents=True, exist_ok=True)
if not Path(SOURCE_ZIP).is_file(): raise FileNotFoundError(f"소스 ZIP을 Drive에 올려주세요: {{SOURCE_ZIP}}")
if not Path(TEACHER_DIR).is_dir(): raise FileNotFoundError(f"교사 폴더를 찾을 수 없습니다: {{TEACHER_DIR}}")
print(f"소스 ZIP 검증 중: {{SOURCE_ZIP}}", flush=True)
with open(SOURCE_ZIP, "rb") as f: actual = hashlib.file_digest(f, "sha256").hexdigest()
if actual != "{sha}": raise ValueError("소스 ZIP SHA-256 불일치")
with zipfile.ZipFile(SOURCE_ZIP) as z:
    manifest = json.loads(z.read("SOURCE-MANIFEST.json"))
    if set(z.namelist()) != set(manifest) | {{"SOURCE-MANIFEST.json"}}: raise ValueError("소스 ZIP 구성 불일치")
    for name, expected in manifest.items():
        if Path(name).is_absolute() or ".." in Path(name).parts: raise ValueError("잘못된 ZIP 경로")
        data = z.read(name)
        if hashlib.sha256(data).hexdigest() != expected: raise ValueError(f"소스 해시 불일치: {{name}}")
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
if sys.version_info[:2] != (3, 12): raise RuntimeError("Python 3.12 필요")
print(f"격리 환경 준비 중: {{venv}}; 로컬 여유 공간: {{shutil.disk_usage(base).free / 1024**3:.1f}} GiB", flush=True)
env = {{k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "TMPDIR") if k in os.environ}}
env.update(PYTHONNOUSERSITE="1", PIP_CONFIG_FILE="/dev/null", HF_HOME=str(base / "cache/huggingface"), XDG_CACHE_HOME=str(base / "cache"))
if not python.exists():
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, env=env)
pip_check = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, env=env)
if pip_check.returncode != 0:
    subprocess.run([sys.executable, "-m", "pip", "--python", str(venv), "install", "--no-input", "--index-url", "https://pypi.org/simple", "pip==24.1.2"], check=True, env=env)
subprocess.run([str(python), "-m", "pip", "install", "--no-input", "--no-cache-dir", "--require-hashes", "--index-url", "https://pypi.org/simple", "--extra-index-url", "https://download.pytorch.org/whl/cu130", "-r", str(source / "requirements-linux-cu130.txt")], check=True, env=env)
subprocess.run([str(python), "-m", "pip", "install", "--no-input", "--no-cache-dir", "--require-hashes", "--index-url", "https://pypi.org/simple", "-r", str(source / "requirements-wasmtime.txt")], check=True, env=env)
wasm = source / "assets/python.wasm"
wasm_sha = "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763"
valid_wasm = False
if wasm.is_file():
    with wasm.open("rb") as f: valid_wasm = hashlib.file_digest(f, "sha256").hexdigest() == wasm_sha
if not valid_wasm:
    print("WASI Python 런타임 다운로드 및 SHA-256 검증 중", flush=True)
    url = "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python%2F3.12.0%2B20231211-040d5a6/python-3.12.0.wasm"
    with urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open(url, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != wasm_sha: raise ValueError("WASI 런타임 SHA-256 불일치")
    wasm.write_bytes(data)
subprocess.run([str(python), str(source / "preflight.py")], check=True, env=env)
''')
    cell('code', '''# 교사 파일을 로컬 디스크에 복사하고 원본 GGUF 매니페스트 기준 검증
teacher = base / "teacher-hf17"
teacher.mkdir(parents=True, exist_ok=True)
expected = json.loads((source / "assets/teacher-sha256.json").read_text())
expected.update(json.loads((source / "assets/teacher-code-sha256.json").read_text()))
missing = [name for name in expected if not (Path(TEACHER_DIR) / name).is_file()]
if missing: raise FileNotFoundError(f"교사 파일 누락: {missing}")
print(f"교사 파일 {len(expected)}개 검사 및 로컬 복사: {teacher}", flush=True)
for name, digest in expected.items():
    src, dst = Path(TEACHER_DIR) / name, teacher / name
    if not src.is_file(): raise FileNotFoundError(src)
    needs_copy = True
    if dst.is_file():
        with dst.open("rb") as f: needs_copy = hashlib.file_digest(f, "sha256").hexdigest() != digest
    if needs_copy:
        size = src.stat().st_size
        free = shutil.disk_usage(base).free
        if size > free: raise RuntimeError(f"로컬 공간 부족: {name}, 필요 {size / 1024**3:.2f} GiB, 여유 {free / 1024**3:.2f} GiB")
        print(f"복사 중: {name} ({size / 1024**3:.2f} GiB)", flush=True)
        shutil.copyfile(src, dst)
    with dst.open("rb") as f: actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest: raise ValueError(f"교사 해시 불일치: {name}")
    print(f"검증 완료: {name}", flush=True)
subprocess.run([str(python), str(source / "preflight.py"), "--teacher-dir", str(teacher), "--manifest", str(source / "assets/teacher-sha256.json")], check=True, env=env)
run_dir.mkdir(parents=True, exist_ok=True)
print("준비 완료:", run_dir, flush=True)
''')
    cell('code', '''# 진행 상황은 이 셀과 Drive 결과 폴더에서 확인
import re
pattern = rf"run[.]py .*--run-dir {re.escape(str(run_dir))} .*--mode (pilot|full)"
if subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0:
    raise RuntimeError("이 RUN_ID의 작업이 이미 실행 중입니다")
options = []
if MODE == "full":
    records = base / "heldout-205.jsonl"
    record_member = "runs/datasets/aime2026-lcbv6-new-003/records.jsonl"
    if not records.exists():
        temporary = records.with_suffix(".partial")
        with zipfile.ZipFile(EVALUATION_DATA_ZIP) as data, data.open(record_member) as stream, temporary.open("wb") as out:
            shutil.copyfileobj(stream, out)
        temporary.replace(records)
    options = ["--heldout-records", str(records)]
subprocess.run([str(python), "-u", str(source / "run.py"),
                "--teacher-dir", str(teacher), "--run-dir", str(run_dir),
                "--work-dir", str(base), "--mode", MODE, *options], check=True, env=env, cwd=str(source))
''')
    nb = {'cells': cells, 'metadata': {
        'accelerator': 'GPU', 'colab': {'gpuType': 'G4', 'runtime_attributes': {'runtime_version': '2026.07'}},
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'},
    }, 'nbformat': 4, 'nbformat_minor': 5}
    (OUT / '18_full_ternary_g4.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'{outzip}: {sha}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts-root', type=Path, default=ARTIFACTS)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir
    build(artifacts_root=args.artifacts_root)
