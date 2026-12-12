"""기존 205문제 평가기의 후보 모델을 Dust 체크포인트에 연결한다."""

from contextlib import contextmanager
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

try:
    from experiments.full_ternary_g4.gptq_format import PREVIOUS_GPTQ_FORMAT, SUPPORTED_GPTQ_FORMATS
except ModuleNotFoundError as exc:
    if exc.name not in ('experiments', 'experiments.full_ternary_g4', 'experiments.full_ternary_g4.gptq_format'):
        raise
    from gptq_format import PREVIOUS_GPTQ_FORMAT, SUPPORTED_GPTQ_FORMATS

CONTEXT_SIZE = 262144
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}


def generation_request(tokens):
    size = len(tokens['tokens'])
    if size < 1 or size >= CONTEXT_SIZE - 1:
        raise ValueError('invalid prompt length')
    return {'id': tokens['id'], 'prompt_tokens': size,
            'max_tokens': CONTEXT_SIZE - size - 1, 'context_size': CONTEXT_SIZE,
            'sampling': dict(SAMPLING), 'seed': 42, 'enable_thinking': True,
            'cache': 'q8_0', 'attempts': 1}


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def validate_checkpoint(checkpoint):
    if (not isinstance(checkpoint, dict) or checkpoint.get('method') != 'dust'
            or type(checkpoint.get('step')) is not int or checkpoint['step'] < 1
            or not isinstance(checkpoint.get('scales'), dict) or not checkpoint['scales']):
        raise ValueError('completed Dust scale checkpoint required')
    return checkpoint


def validate_gptq_manifest(manifest):
    if (not isinstance(manifest, dict)
            or manifest.get('format') not in SUPPORTED_GPTQ_FORMATS
            or manifest.get('model_layers') != 30 or manifest.get('quantized_layers') != 30
            or manifest.get('linear_backend') not in ('reference', 'hip')):
        raise ValueError('full GPTQ checkpoint required')


def validate_dust_lineage(identity, checkpoint, state, phase, name):
    checkpoint = validate_checkpoint(checkpoint)
    if (identity.get('method') != 'dust' or identity.get('mode') != 'full'
            or not isinstance(state, dict) or state.get('method') != 'dust'
            or state.get('recipe') != identity.get('dust_recipe')
            or checkpoint.get('recipe') != identity.get('dust_recipe')
            or state.get('best_step') != checkpoint['step']
            or type(state.get('done')) is not int or state['done'] < checkpoint['step']
            or name != f"best-dust-scales-{checkpoint['step']:03d}.pt"
            or phase.get('status') != 'complete'):
        raise ValueError('selected completed Dust checkpoint required')


def validate_gptq_lineage(identity, calibration, traces, gptq):
    if not calibration or traces.get('calibration') != signature(calibration):
        raise ValueError('calibration trace identity mismatch')
    expected_format = identity.get('gptq_format', PREVIOUS_GPTQ_FORMAT)
    if (expected_format not in SUPPORTED_GPTQ_FORMATS
            or gptq.get('identity') != signature({'run': signature(identity), 'calibration': calibration})
            or gptq.get('format') != expected_format
            or gptq.get('quantized_layers') != 30
            or gptq.get('linear_backend') not in ('reference', 'hip')):
        raise ValueError('GPTQ lineage mismatch')


def source_identity(teacher_dir, gptq_dir, scales):
    import torch
    from tools import putare_lcb_torch as baseline

    teacher, gptq, scales = Path(teacher_dir), Path(gptq_dir), Path(scales)
    teacher_files = {name: _sha256(teacher / name) for name in baseline.TEACHER_HASHES}
    if teacher_files != baseline.TEACHER_HASHES:
        raise ValueError('teacher model identity mismatch')
    root = gptq.parent
    if scales.parent.resolve() != root.resolve():
        raise ValueError('Dust scales and GPTQ must belong to same run')
    identity_path = root / 'run-identity.json'
    identity = json.loads(identity_path.read_text(encoding='utf-8'))
    if identity.get('method') != 'dust' or identity.get('mode') != 'full':
        raise ValueError('full Dust run required')
    expected_teacher = identity.get('teacher', {})
    if not expected_teacher or any(teacher_files.get(name) != digest for name, digest in expected_teacher.items()):
        raise ValueError('Dust teacher identity mismatch')
    manifest = torch.load(gptq / 'manifest.pt', map_location='cpu', weights_only=True)
    validate_gptq_manifest(manifest)
    trace_path = root / 'trace-digests.json'
    traces = json.loads(trace_path.read_text(encoding='utf-8'))
    calibration_path = root / 'calibration.jsonl'
    calibration = [row for line in calibration_path.read_text(encoding='utf-8').splitlines()
                   if (row := json.loads(line)).get('usable') is True]
    gptq_identity = torch.load(gptq / 'identity.pt', map_location='cpu', weights_only=True)
    validate_gptq_lineage(identity, calibration, traces, gptq_identity)
    if gptq_identity['format'] != manifest['format']:
        raise ValueError('GPTQ format identity mismatch')
    if gptq_identity['linear_backend'] != manifest['linear_backend']:
        raise ValueError('GPTQ backend identity mismatch')
    checkpoint = torch.load(scales, map_location='cpu', weights_only=True)
    dust_path = root / 'dust-distill.pt'
    phase_path = root / 'phase-metrics' / 'dust.json'
    state = torch.load(dust_path, map_location='cpu', weights_only=True)
    phase = json.loads(phase_path.read_text(encoding='utf-8'))
    validate_dust_lineage(identity, checkpoint, state, phase, scales.name)
    before, after = (json.loads((root / name).read_text(encoding='utf-8'))
                     for name in ('expert-before.json', 'expert-after.json'))
    if before != after or not before.get('sha256') or not before.get('tensors'):
        raise ValueError('expert invariance proof mismatch')
    files = ['identity.pt', 'manifest.pt', 'tied.pt'] + [f'layer-{i:03d}.pt' for i in range(30)]
    return {'teacher': teacher_files, 'gptq': {name: _sha256(gptq / name) for name in files},
            'scales': _sha256(scales), 'dust_run_identity': _sha256(identity_path),
            'dust_state': _sha256(dust_path), 'dust_phase': _sha256(phase_path),
            'calibration': _sha256(calibration_path), 'trace_identity': _sha256(trace_path),
            'expert_identity': before, 'bridge_sha256': _sha256(__file__)}


def _experiment_modules(experiment_source):
    source = Path(experiment_source).resolve(strict=True)
    sys.path.insert(0, str(source))
    modules = []
    for name in ('quant', 'run'):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != source / (name + '.py'):
            raise ValueError(f'experiment module identity mismatch: {name}')
        modules.append(module)
    return modules


def load_model(teacher_dir, gptq_dir, scales, profile, experiment_source, device):
    import torch

    if profile not in ('teacher', 'candidate'):
        raise ValueError('invalid model profile')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    quant, run = _experiment_modules(experiment_source)
    model = quant.load_teacher(teacher_dir, device)
    verify_model_context(model.config)
    if profile == 'candidate':
        identity = json.loads((Path(gptq_dir).parent / 'run-identity.json').read_text(encoding='utf-8'))
        if identity.get('sources', {}).get('quant.py') != _sha256(Path(experiment_source) / 'quant.py'):
            raise ValueError('GPTQ source identity mismatch')
        dust = importlib.import_module('dust_distill')
        dust_path = Path(experiment_source).resolve() / 'dust_distill.py'
        if (Path(dust.__file__).resolve() != dust_path
                or identity.get('sources', {}).get('dust_distill.py') != _sha256(dust_path)):
            raise ValueError('Dust source identity mismatch')
        before = run.expert_identity(model)
        quant.load_quantized(model, gptq_dir, linear_backend='reference')
        checkpoint = validate_checkpoint(torch.load(scales, map_location='cpu', weights_only=True))
        _, params = dust.dust_optimizer(model, quant, checkpoint['recipe'])
        run.load_scales(params, checkpoint['scales'])
        if run.expert_identity(model) != before:
            raise ValueError('routed expert weights or scales changed')
    model.eval()
    return model


def verify_model_context(config):
    text = config.get_text_config(decoder=True) if hasattr(config, 'get_text_config') else getattr(config, 'text_config', config)
    if type(getattr(text, 'max_position_embeddings', None)) is not int or text.max_position_embeddings < CONTEXT_SIZE:
        raise ValueError('model does not support the required context length')


def validate_primary_reports(reports):
    if set(reports) != {'aime', 'lcb'}:
        raise ValueError('complete primary reports required')
    for domain, count in (('aime', 30), ('lcb', 175)):
        report = reports[domain]
        cases = report.get('cases', [])
        if (report.get('total') != count or len(cases) != count
                or len({case.get('id') for case in cases}) != count
                or any(type(case.get(side, {}).get('passed')) is not bool
                       for case in cases for side in ('teacher', 'candidate'))):
            raise ValueError(f'{domain} complete paired results required')
        teacher = sum(case['teacher']['passed'] for case in cases)
        candidate = sum(case['candidate']['passed'] for case in cases)
        if report.get('teacher_pass') != teacher or report.get('candidate_pass') != candidate:
            raise ValueError(f'{domain} report counts mismatch')
        if candidate < teacher:
            raise ValueError(f'{domain} primary regression')


def select_norm_variant(primary, norm):
    if set(primary) != {'aime', 'lcb'} or set(norm) != {'aime', 'lcb'}:
        raise ValueError('both domain results required')
    for domain in ('aime', 'lcb'):
        if norm[domain]['teacher_pass'] != primary[domain]['candidate_pass']:
            raise ValueError(f'{domain} baseline score mismatch')
    return ('with-final-norm' if all(norm[d]['candidate_pass'] >= primary[d]['candidate_pass']
                                     for d in ('aime', 'lcb')) else 'main')


def validate_norm_artifact(path, proof):
    import torch

    artifact = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(artifact, dict) or artifact.get('format') != 'putare_final_norm_v1'
            or artifact.get('primary_proof') != proof
            or type(artifact.get('width')) is not int or artifact['width'] < 1 or artifact['width'] % 64
            or not isinstance(artifact.get('eps'), (float, int)) or not math.isfinite(artifact['eps']) or artifact['eps'] <= 0
            or not isinstance(artifact.get('state'), dict)):
        raise ValueError('final norm artifact identity mismatch')
    state=artifact['state']; width=artifact['width']
    if (set(state) != {'packed_codes','s0','log_mult'}
            or state['packed_codes'].dtype != torch.uint8 or state['packed_codes'].shape != (width//4,)
            or state['s0'].dtype != torch.float32 or state['s0'].shape != (width//64,)
            or state['log_mult'].dtype != torch.float32 or state['log_mult'].shape != (width//64,)
            or not state['s0'].isfinite().all() or (state['s0'] < 0).any()
            or not state['log_mult'].isfinite().all()):
        raise ValueError('invalid final norm tensor state')
    if any(bool(((state['packed_codes'] >> shift) & 3 == 3).any()) for shift in (0,2,4,6)):
        raise ValueError('invalid final norm ternary code')
    return {**artifact, 'digest': _sha256(path)}


def apply_final_norm(model, experiment_source, artifact):
    quant, _ = _experiment_modules(experiment_source)
    norm = quant.quantize_final_norm(model)
    if norm.width != artifact['width'] or norm.eps != artifact['eps']:
        raise ValueError('final norm architecture mismatch')
    norm.load_state_dict(artifact['state'], strict=True)
    if not all(value.isfinite().all() for value in norm.state_dict().values()):
        raise ValueError('non-finite final norm state')
    model.eval()
    return model


@contextmanager
def adapt_norm_engine(engine, norm_path, primary_proof):
    with adapt_engine(engine):
        base_source, base_load = engine.source_identity, engine.load_model

        def norm_source(teacher_dir, gptq_dir, scales):
            artifact = validate_norm_artifact(norm_path, primary_proof)
            source = base_source(teacher_dir, gptq_dir, scales)
            if primary_proof.get('sources') is not None and source != primary_proof['sources']:
                raise ValueError('primary model source mismatch')
            return {**source, 'variant': 'with-final-norm', 'norm_sha256': artifact['digest'],
                    'primary_proof': primary_proof}

        def norm_load(teacher_dir, gptq_dir, scales, profile, experiment_source, device):
            if profile not in ('teacher', 'candidate'):
                raise ValueError('invalid model profile')
            artifact = validate_norm_artifact(norm_path, primary_proof)
            if primary_proof.get('sources') is not None and base_source(teacher_dir,gptq_dir,scales) != primary_proof['sources']:
                raise ValueError('primary model source mismatch')
            model = base_load(teacher_dir, gptq_dir, scales, 'candidate', experiment_source, device)
            return apply_final_norm(model, experiment_source, artifact) if profile == 'candidate' else model

        engine.source_identity, engine.load_model = norm_source, norm_load
        try:
            yield engine
        finally:
            engine.source_identity, engine.load_model = base_source, base_load


def verify_cache_storage(cache):
    import torch

    if not cache.layers:
        raise ValueError('Q8 cache has no layers')
    for layer in cache.layers:
        if (layer.keys is None or layer.values is None or layer.key_scales is None or layer.value_scales is None
                or layer.keys.dtype != torch.int8 or layer.values.dtype != torch.int8
                or layer.key_scales.dtype != torch.float16 or layer.value_scales.dtype != torch.float16):
            raise ValueError('Q8 K/V storage is invalid')


def verify_capacity_evidence(evidence):
    if set(evidence) != {'teacher', 'candidate'}:
        raise ValueError('capacity must cover both profiles')
    for result in evidence.values():
        if result.get('context') != CONTEXT_SIZE or result.get('update_completed') is not True:
            raise ValueError('full context cache capacity not verified')


def _verified_generation(previous, *args, **kwargs):
    from tools import putare_lcb_q8_cache as cache_module

    original = cache_module.make_q8_cache
    seen, expected = set(), set()

    def verified_factory(config):
        cache = original(config)
        if not cache.layers:
            raise ValueError('Q8 cache has no layers')
        for layer in cache.layers:
            expected.add(id(layer))
            update = layer.update

            def verified_update(*a, _layer=layer, _update=update, **kw):
                result = _update(*a, **kw)
                verify_cache_storage(SimpleNamespace(layers=[_layer]))
                seen.add(id(_layer))
                return result

            layer.update = verified_update
        return cache

    cache_module.make_q8_cache = verified_factory
    try:
        result = previous(*args, **kwargs)
    finally:
        cache_module.make_q8_cache = original
    if not expected or seen != expected:
        raise ValueError('Q8 cache did not update every attention layer')
    return {**result, 'kv_storage_verified': {'key':'q8_0', 'value':'q8_0', 'layers':len(seen)}}


@contextmanager
def adapt_engine(engine):
    if engine.generation_request({'id': 'check', 'tokens': [1, 2, 3]}) != generation_request({'id': 'check', 'tokens': [1, 2, 3]}):
        raise ValueError('historical generation protocol mismatch')
    previous_source, previous_load = engine.source_identity, engine.load_model
    previous_generate = getattr(engine, '_generate_tokens', None)
    engine.source_identity, engine.load_model = source_identity, load_model
    if previous_generate is not None:
        engine._generate_tokens = lambda *args, **kwargs: _verified_generation(previous_generate, *args, **kwargs)
    try:
        yield engine
    finally:
        engine.source_identity, engine.load_model = previous_source, previous_load
        if previous_generate is not None:
            engine._generate_tokens = previous_generate


def verified_primary(engine, directories, snapshot, teacher_dir, gptq_dir, scales):
    """실제 답안과 채점을 검증하고 영역별 비교 결과에 대한 불변 증거를 만든다."""
    if set(directories) != {'aime','lcb'}:
        raise ValueError('complete primary directories required')
    reports, evidence, sources, runtime = {}, {}, None, None
    with adapt_engine(engine):
        for suite in ('aime','lcb'):
            directory=Path(directories[suite])
            records,identity,dry=engine._check(directory,snapshot,teacher_dir,gptq_dir,scales,suite=suite)
            current_runtime=json.loads((directory/'runtime-identity.json').read_text(encoding='utf-8'))
            if sources is not None and (identity['sources']!=sources or current_runtime!=runtime):
                raise ValueError('primary runtime or model differs between domains')
            sources,runtime=identity['sources'],current_runtime
            report=engine.compare(directory,snapshot,suite=suite)
            identity_hash=engine.canonical_hash(identity)
            for profile in ('teacher','candidate'):
                for number,(row,request) in enumerate(zip(records,dry['requests'],strict=True),1):
                    answer=engine._answer(directory/profile,number,row,identity_hash,request)
                    if answer.get('result',{}).get('kv_storage_verified') != {'key':'q8_0','value':'q8_0','layers':30}:
                        raise ValueError('Q8 KV verification missing from primary answer')
            reports[suite]=report
            evidence[suite]={'comparison_sha256':_sha256(directory/'comparison-report.json'),
                             'identity_sha256':_sha256(directory/'identity.json'),
                             'runtime_sha256':_sha256(directory/'runtime-identity.json')}
    validate_primary_reports(reports)
    return {'sources':sources,'domains':evidence},reports


def prepare_final_norm(engine, directories, snapshot, teacher_dir, gptq_dir, scales,
                       experiment_source, device, destination):
    import torch

    proof,_=verified_primary(engine,directories,snapshot,teacher_dir,gptq_dir,scales)
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('final norm artifact already exists')
    model=load_model(teacher_dir,gptq_dir,scales,'candidate',experiment_source,device)
    quant,_=_experiment_modules(experiment_source)
    norm=quant.quantize_final_norm(model)
    state={key:value.detach().cpu().clone() for key,value in norm.state_dict().items()}
    artifact={'format':'putare_final_norm_v1','primary_proof':proof,'state':state,
              'eps':float(norm.eps),'width':int(norm.width)}
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='wb',dir=destination.parent,
                                         prefix=destination.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            torch.save(artifact,stream)
            stream.flush(); os.fsync(stream.fileno())
        validate_norm_artifact(temporary,proof)
        # Drive의 hard link 지원 없이도 기존 목적 파일을 덮어쓰지 않는다.
        with destination.open('xb') as output, temporary.open('rb') as source:
            shutil.copyfileobj(source,output)
            output.flush(); os.fsync(output.fileno())
        validate_norm_artifact(destination,proof)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'path':str(destination),'sha256':_sha256(destination),'primary_proof':proof}


def verified_norm_reports(engine, primary_directories, norm_directories, snapshot,
                          teacher_dir, gptq_dir, scales, norm_path):
    from tools.comparison205 import grade_cached

    proof,primary=verified_primary(engine,primary_directories,snapshot,teacher_dir,gptq_dir,scales)
    if set(norm_directories) != {'aime','lcb'}:
        raise ValueError('complete final norm directories required')
    results={}
    with adapt_norm_engine(engine,norm_path,proof):
        for suite in ('aime','lcb'):
            directory=Path(norm_directories[suite])
            records,identity,dry=engine._check(directory,snapshot,teacher_dir,gptq_dir,scales,suite=suite)
            if json.loads((directory/'runtime-identity.json').read_text(encoding='utf-8')) != json.loads(
                    (Path(primary_directories[suite])/'runtime-identity.json').read_text(encoding='utf-8')):
                raise ValueError('final norm runtime differs from primary')
            identity_hash=engine.canonical_hash(identity)
            graded=json.loads((directory/'candidate'/'grade-report.json').read_text(encoding='utf-8'))
            if graded.get('identity_hash') != identity_hash or set(graded.get('cases',{})) != {row['id'] for row in records}:
                raise ValueError('final norm complete grading required')
            cases=[]
            baseline={case['id']:case['candidate'] for case in primary[suite]['cases']}
            for number,(row,request) in enumerate(zip(records,dry['requests'],strict=True),1):
                answer=engine._answer(directory/'candidate',number,row,identity_hash,request)
                if answer.get('result',{}).get('kv_storage_verified') != {'key':'q8_0','value':'q8_0','layers':30}:
                    raise ValueError('Q8 KV verification missing from final norm answer')
                verdict=grade_cached(directory/'candidate'/'grading'/f'{number:03d}.json',answer,
                                     lambda: (_ for _ in ()).throw(ValueError('missing norm grade')))
                if graded['cases'].get(row['id']) != verdict:
                    raise ValueError('final norm grading mismatch')
                cases.append({'id':row['id'],'teacher':baseline[row['id']],'candidate':verdict})
            results[suite]=engine.paired_report(records,baseline,{case['id']:case['candidate'] for case in cases})
    return {'selected':select_norm_variant(primary,results),'primary':primary,'final_norm':results,
            'primary_proof':proof,'norm_sha256':_sha256(norm_path)}


def main():
    from tools import putare_lcb_torch as engine
    if len(sys.argv)>1 and sys.argv[1] in ('prepare-final-norm','final-norm','select-final-norm'):
        action=sys.argv[1]
        parser=argparse.ArgumentParser(description='검증된 205문제 평가 후 최종 norm 후보 평가')
        for name in ('primary-aime','primary-lcb','snapshot','teacher-dir','gptq-dir','scales'):
            parser.add_argument('--'+name,required=True)
        if action in ('final-norm','select-final-norm'):
            parser.add_argument('--norm-artifact',required=True)
        if action=='prepare-final-norm':
            parser.add_argument('--experiment-source',required=True)
            parser.add_argument('--device',default='cuda')
            parser.add_argument('--destination',required=True)
        if action=='select-final-norm':
            parser.add_argument('--norm-aime',required=True)
            parser.add_argument('--norm-lcb',required=True)
        args,remaining=parser.parse_known_args(sys.argv[2:])
        primary={'aime':args.primary_aime,'lcb':args.primary_lcb}
        if action=='prepare-final-norm':
            if remaining: parser.error('unexpected arguments')
            result=prepare_final_norm(engine,primary,args.snapshot,args.teacher_dir,args.gptq_dir,args.scales,
                                      args.experiment_source,args.device,args.destination)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            return
        if action=='select-final-norm':
            if remaining: parser.error('unexpected arguments')
            result=verified_norm_reports(engine,primary,{'aime':args.norm_aime,'lcb':args.norm_lcb},
                                         args.snapshot,args.teacher_dir,args.gptq_dir,args.scales,args.norm_artifact)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            return
        proof,_=verified_primary(engine,primary,args.snapshot,args.teacher_dir,args.gptq_dir,args.scales)
        validate_norm_artifact(args.norm_artifact,proof)
        sys.argv=[sys.argv[0],*remaining,'--snapshot',args.snapshot,'--teacher-dir',args.teacher_dir,
                  '--gptq-dir',args.gptq_dir,'--scales',args.scales]
        with adapt_norm_engine(engine,args.norm_artifact,proof):
            engine.main()
        return
    with adapt_engine(engine):
        engine.main()


if __name__ == '__main__':
    main()
