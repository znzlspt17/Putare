"""Export and independently verify a self-contained Hugging Face model."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
from transformers import AutoTokenizer
from .artifacts import atomic_torch_save, atomic_write_json, sha256_file, storage_path, require_free_space, tensor_payload_bytes
from .evaluation import evaluate_stage
from .modeling_putare import PutareForCausalLM


def trace_quality_description(config, root):
    generation = config.get('teacher_generation')
    if generation is None:
        return ''
    path = Path(root)/'traces'/'quality-report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    if report.get('teacher_generation', generation) != generation or report.get('trace_quality', config['trace_quality']) != config['trace_quality']:
        raise ValueError('trace quality report profile mismatch')
    records = report['records']
    counts = []
    for split in ('train', 'calibration'):
        rows = [row for row in records if row['split'] == split]
        counts.append(f"{split}: {sum(row['accepted'] is True for row in rows)} accepted / {sum(row['accepted'] is False for row in rows)} excluded")
    return (f"Teacher traces: thinking ON; sampling temperature={generation['temperature']}, "
            f"top_p={generation['top_p']}, top_k={generation['top_k']}; " + '; '.join(counts) + '. '
            'The exact-line repetition detector is heuristic and incomplete; non-EOS traces are excluded. '
            'Teacher-forced metrics use thinking_on_empty_thought_fixed_answer and do not measure generated reasoning trajectories.\n\n')


def export_stage(config, root, state):
    root = Path(root)
    for dep in ('evaluate','distill'):
        if not state.is_complete(dep): raise ValueError(f'export requires completed {dep}')
    evaluation_outputs = evaluate_stage(config, root, state, include_distill=True)
    metrics_path = evaluation_outputs[0]
    target = root/'export'
    target.mkdir(parents=True, exist_ok=True)
    device = config.get('device','cuda')
    model = PutareForCausalLM.from_pretrained(root/'distill', local_files_only=True).to(device).eval()
    download = storage_path(root, config, 'download')
    tokenizer = AutoTokenizer.from_pretrained(download, local_files_only=True, token=False)
    row = json.loads((root/'data/dev.json').read_text(encoding='utf-8'))[0]
    prompt = row['prompt']
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(prompt, return_tensors='pt')['input_ids'].to(device)
    if tokens.shape[-1] == 0: raise ValueError('verification prompt has no tokens')
    # 2026-11-12: 저장 전 기준값을 별도로 고정해 직렬화와 독립 로더 오류를 함께 탐지한다.
    with torch.no_grad():
        logits = model(input_ids=tokens, use_cache=False).logits.float().cpu()
        generated = model.generate(input_ids=tokens, max_new_tokens=2, do_sample=False).cpu()
    baseline = root/'verify-baseline.pt'
    atomic_torch_save(baseline, {'prompt':prompt, 'input_ids':tokens.cpu(), 'logits':logits, 'generated':generated})
    require_free_space(target, tensor_payload_bytes(model.state_dict()) + 16 * 1024 * 1024, context='HF model export')
    model.save_pretrained(target, safe_serialization=True)
    tokenizer.save_pretrained(target)
    atomic_write_json(target/'storage-report.json', _storage_report(target, model))
    package = Path(__file__).resolve().parent.parent
    for path in (package/'provenance').glob('*'):
        if path.is_file():
            dest = target/'provenance'/path.name; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path,dest)
    shutil.copy2(config['mapping_path'], target/'provenance'/'e80-mapping.json')
    shutil.copy2(package/'requirements-linux-cu130.txt', target/'requirements-linux-cu130.txt')
    source_card = download/'README.md'
    if not source_card.is_file(): raise ValueError('download is missing source README.md')
    shutil.copy2(source_card, target/'SOURCE-CARD.md')
    source_license = download/'LICENSE'
    if not source_license.is_file():
        # 2026-11-12: 원본 저장소에 LICENSE가 없을 때 고정 revision의 공식 라이선스 사본만 사용한다.
        metadata = json.loads((package/'provenance/gemma4-license-source.json').read_text(encoding='utf-8'))
        card = source_card.read_text(encoding='utf-8')
        import re
        header = card.split('---', 2)[1] if card.startswith('---') and card.count('---') >= 2 else ''
        def card_value(key):
            match = re.search(r'^' + key + r':\s*["\x27]?([^\s"\x27]+)', header, re.MULTILINE)
            return match.group(1) if match else None
        source_license = package/'provenance'/metadata['text_file']
        if (config.get('base_repo') != metadata['base_repo'] or config.get('base_revision') != metadata['base_revision']
                or card_value('license') != metadata['license_id'] or card_value('license_link') != metadata['license_link']
                or sha256_file(source_license) != metadata['sha256']):
            raise ValueError('official license source, revision, card or hash mismatch')
    shutil.copy2(source_license, target/'LICENSE')
    (target/'README.md').write_text('# Putare E80 ternary experiment\n\n'
        'Experimental PyTorch model; see SOURCE-CARD.md, LICENSE and provenance for upstream conditions.\n'
        'Expert weights contain packed 2-bit ternary codes, FP32 scales and signs; storage-report.json gives actual sizes.\n'
        'Install the pinned dependencies in requirements-linux-cu130.txt. Loading custom model code requires '
        '`trust_remote_code=True`; review the included Python files before loading. CUDA BF16 is required for the '
        'full model; CPU was tested only on a small fixture. This export is not GGUF and requires Transformers.\n\n'
        '```python\nfrom transformers import AutoModelForCausalLM, AutoTokenizer\n'
        'tokenizer = AutoTokenizer.from_pretrained("./export", local_files_only=True, trust_remote_code=True)\n'
        'model = AutoModelForCausalLM.from_pretrained("./export", local_files_only=True, trust_remote_code=True)\n```\n\n'
        'Metrics use teacher-forced provided answers, not benchmark accuracy. All checkpoints are compared on dev; '
        'final compares BF16, GPTQ, and the saved final distill model selected before final evaluation.\n\n'
        + trace_quality_description(config, root)
        + ('Distillation uses the OpenBonsai top-k plus tail objective and Q Labs Dust activation perturbations. '
           'The expert routing and scale-only update are adaptations; see provenance and experiment config for '
           'the exact source revisions and recipe. Dust uses forward passes without backpropagation. '
           'No quality or speed improvement is implied by the method.\n\n' if config.get('distillation_method') == 'dust' else '') +
        '```json\n'+metrics_path.read_text(encoding='utf-8')+'\n```\n', encoding='utf-8')
    # 2026-11-12: 설정과 실측 기록만 보존하고 원문 데이터와 학습 상태는 배포하지 않는다.
    experiment = target/'experiment'
    atomic_write_json(experiment/'config.json', config)
    records = ['preflight.json', 'data/manifest.json', 'quantize/quantization-report.json',
                     'distill/curve.jsonl', 'distill/progress.json',
                     'export-evaluation/metrics.json', 'export-evaluation/selection.json']
    if config.get('teacher_generation') is not None:
        records.append('traces/quality-report.json')
    for relative in records:
        source = root/relative
        if not source.is_file():
            raise ValueError(f'missing experiment record: {relative}')
        destination = experiment/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if sha256_file(source) != sha256_file(destination):
            raise IOError(f'experiment record copy mismatch: {relative}')
    manifest = target/'export-manifest.json'
    atomic_write_json(manifest, {'files':{p.relative_to(target).as_posix():sha256_file(p) for p in sorted(target.rglob('*')) if p.is_file() and p != manifest}})
    return evaluation_outputs + [baseline] + sorted(p for p in target.rglob('*') if p.is_file())


def verify_stage(config, root, state):
    root = Path(root).resolve()
    if not state.is_complete('export'): raise ValueError('verify requires completed export')
    target = root/'export'
    baseline = torch.load(root/'verify-baseline.pt', map_location='cpu', weights_only=True)
    # 2026-11-12: 빈 작업 디렉터리와 독립 HF 캐시를 사용해 원본 패키지 의존성을 검출한다.
    script = """import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p, inp, out, device = sys.argv[1:]
t = AutoTokenizer.from_pretrained(p, local_files_only=True, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, trust_remote_code=True).to(device).eval()
baseline = torch.load(inp, map_location=device, weights_only=True)
x = baseline['input_ids']
if not torch.equal(t(baseline['prompt'], return_tensors='pt')['input_ids'].to(device), x):
    raise ValueError('reloaded tokenizer differs from original')
with torch.no_grad():
    logits = m(input_ids=x, use_cache=False).logits.float().cpu()
    generated = m.generate(input_ids=x, max_new_tokens=2, do_sample=False).cpu()
torch.save({'logits':logits,'generated':generated}, out)
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); result = tmp/'result.pt'; program = tmp/'verify.py'
        program.write_text(script, encoding='utf-8')
        # 2026-11-16: 격리 로더에서도 CUDA 드라이버의 공유 라이브러리 검색 경로를 유지한다.
        env = {k:os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','LD_LIBRARY_PATH') if k in os.environ}
        env.update({'PYTHONPATH':'', 'HF_HOME':str(tmp/'hf'), 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'})
        # 2026-11-16: 독립 프로세스의 traceback을 보존해 로더와 추론 오류를 구분할 수 있게 한다.
        try:
            subprocess.run([sys.executable, str(program), str(target), str(root/'verify-baseline.pt'), str(result), str(config.get('device','cuda'))],
                           cwd=tmp, env=env, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'independent verification process failed (exit {exc.returncode})\n'
                               f'stdout:\n{exc.stdout or ""}\nstderr:\n{exc.stderr or ""}') from exc
        output_hash = sha256_file(result)
        actual = torch.load(result, map_location='cpu', weights_only=True)
    difference = (baseline['logits'] - actual['logits']).abs().max().item()
    atol = float(config.get('verification_atol', .002)); rtol = float(config.get('verification_rtol', .002))
    equal = bool(torch.equal(baseline['generated'], actual['generated']))
    passed = equal and bool(torch.allclose(baseline['logits'], actual['logits'], atol=atol, rtol=rtol))
    report = root/'verify'/'report.json'
    atomic_write_json(report, {'passed':passed, 'max_abs_difference':difference, 'atol':atol, 'rtol':rtol,
                               'generation_equal':equal, 'baseline_sha256':sha256_file(root/'verify-baseline.pt'),
                               'result_sha256':output_hash, 'export_manifest_sha256':sha256_file(target/'export-manifest.json')})
    if not passed: raise ValueError('independent export verification failed')
    return [report]



def _storage_report(target, model):
    # 2026-11-12: 실제 저장 tensor 크기와 padding 전후 분모를 구분해 압축률을 과장하지 않는다.
    import math
    from safetensors import safe_open
    widths = {'I8':1, 'U8':1, 'BOOL':1, 'I16':2, 'U16':2, 'F16':2, 'BF16':2,
              'I32':4, 'U32':4, 'F32':4, 'I64':8, 'U64':8, 'F64':8}
    totals = {'code_bytes':0, 'scales_bytes':0, 'signs_bytes':0, 'nonexpert_bytes':0}
    codes = 0
    padding_bits = 0
    from .quantization import TernaryLinear
    shapes = {name + '.packed_codes': module.logical_shape for name, module in model.named_modules() if isinstance(module, TernaryLinear)}
    files = sorted(target.glob('*.safetensors'))
    if not files: raise ValueError('export has no safetensors weights')
    for path in files:
        with safe_open(path, framework='pt', device='cpu') as shard:
            for key in shard.keys():
                tensor = shard.get_slice(key)
                size = math.prod(tensor.get_shape()) * widths[tensor.get_dtype()]
                if '.experts.experts.' in key and key.endswith('.packed_codes'):
                    if key not in shapes or tensor.get_dtype() != 'U8': raise ValueError(f'invalid packed tensor: {key}')
                    elements = math.prod(shapes.pop(key))
                    if size != (elements + 3) // 4: raise ValueError(f'invalid packed size: {key}')
                    totals['code_bytes'] += size; codes += elements; padding_bits += 8 * size - 2 * elements
                elif '.experts.experts.' in key and key.endswith(('.s0','.log_mult')):
                    totals['scales_bytes'] += size
                elif '.experts.experts.' in key and key.endswith('.signs'):
                    totals['signs_bytes'] += size
                elif '.experts.experts.' in key:
                    raise ValueError(f'unrecognized expert tensor: {key}')
                else: totals['nonexpert_bytes'] += size
    cfg = model.config.text_config
    logical = cfg.num_hidden_layers * cfg.num_experts * 3 * cfg.hidden_size * cfg.moe_intermediate_size
    if shapes or not codes or not logical: raise ValueError('missing ternary expert codes')
    expert_bytes = totals['code_bytes'] + totals['scales_bytes'] + totals['signs_bytes']
    header_bytes = sum(p.stat().st_size for p in files) - sum(totals.values())
    totals.update({name + '_bits': 8 * totals[name + '_bytes'] for name in ('code', 'scales', 'signs', 'nonexpert')})
    totals.update({'safetensors_file_bytes':sum(p.stat().st_size for p in files),
                   'stored_code_bits':2, 'ideal_ternary_bits':math.log2(3), 'packed':True,
                   'code_padding_bits':padding_bits, 'safetensors_header_bytes':header_bytes,
                   'padded_code_elements':codes, 'logical_code_elements':logical,
                   'expert_effective_bits_per_padded_weight':8*expert_bytes/codes,
                   'expert_effective_bits_per_logical_weight':8*expert_bytes/logical,
                   'effective_bits_include':'codes, s0, log_mult, signs; excludes nonexpert tensors and safetensors headers'})
    return totals
