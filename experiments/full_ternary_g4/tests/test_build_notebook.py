import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def make_artifacts(tmp_path):
    artifacts = tmp_path / 'artifacts'
    for name in ('rust-native-validation', 'gguf', 'hf17'):
        (artifacts / name).mkdir(parents=True)
    (artifacts / 'rust-native-validation/desktop-full-and-long-quality-cases.json').write_text(
        json.dumps([{'id': i} for i in range(24)]), encoding='utf-8')
    (artifacts / 'gguf/manifest.json').write_text(
        json.dumps({'source_sha256': {'model': 'teacher-hash'}}), encoding='utf-8')
    (artifacts / 'hf17/export-manifest.json').write_text(
        json.dumps({'files': {'modeling_putare.py': 'code-hash'}}), encoding='utf-8')
    return artifacts


def test_builder_accepts_external_artifacts_directory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    artifacts = make_artifacts(tmp_path)
    output = tmp_path / 'out'
    output.mkdir()
    subprocess.run([sys.executable, str(root / 'build_notebook.py'),
                    '--artifacts-root', str(artifacts), '--output-dir', str(output)], check=True)
    with zipfile.ZipFile(output / '18_full_ternary_g4_source.zip') as bundle:
        teacher = json.loads(bundle.read('assets/teacher-sha256.json'))
        assert teacher == {'model': 'teacher-hash'}


def test_18_default_starts_new_dust_pilot_and_bundles_its_runtime(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("build_putare18_notebook", root / "build_notebook.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    builder.OUT = tmp_path
    builder.ARTIFACTS = make_artifacts(tmp_path)
    builder.build()
    notebook = json.loads((tmp_path / "18_full_ternary_g4.ipynb").read_text(encoding="utf-8"))
    settings = "".join(notebook["cells"][1]["source"])
    assert 'RUN_ID = "full-ternary-gptq-v3-001"' in settings
    assert 'MODE = "pilot"' in settings
    assert "full-ternary-g4-002" not in json.dumps(notebook)
    with zipfile.ZipFile(tmp_path / "18_full_ternary_g4_source.zip") as bundle:
        manifest = json.loads(bundle.read("SOURCE-MANIFEST.json"))
        assert bundle.read("quant.py") == (root / "quant.py").read_bytes()
        assert "gptq_format.py" in manifest
        assert "dust_distill.py" in manifest
        assert "putare_ternary/dust.py" in manifest
        assert {"packed_hip.py", "packed_hip.hip", "expert_packed_hip.py", "dust_depth_grouped.py",
                "evaluation205.py"} <= set(manifest)
