"""중지된 평가 JSONL을 검증해 복구한다. 실행 중인 작업에는 사용하지 않는다."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

_FIELDS={'identity','id','dataset','status','response','truncated','reason','generation_limit'}
_THINKING_FIELDS={'raw_text','stop_reason','seed','sampling','enable_thinking'}
_GROUPS={'math','code','dev','long'}
_GENERATIONS={'chat-no-thinking-v1','thinking-sampled-v1'}


def _hash(data): return hashlib.sha256(data).hexdigest()


def expected_identity(run_id,cases,*,generation='chat-no-thinking-v1'):
    if generation not in _GENERATIONS: raise ValueError('invalid generation protocol')
    value={'run_id':run_id,'cases':cases,'scoring':'wasi-v1','generation':generation}
    return _hash(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())


def _pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise ValueError('duplicate JSON key')
        result[key]=value
    return result


def _json(raw):
    return json.loads(raw,object_pairs_hook=_pairs,parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON value')))


def _cases(group,cases):
    if group not in _GROUPS: raise ValueError('unsupported evaluation group')
    if not isinstance(cases,list) or not cases: raise ValueError('empty cases')
    selected=[]
    for case in cases:
        if not isinstance(case,dict): raise ValueError('invalid case')
        if group=='math' and case.get('kind')!='math': continue
        if group=='code' and case.get('kind')!='code': continue
        if group=='math' and case.get('dataset')!='openai/gsm8k': raise ValueError('wrong math dataset')
        if group=='code' and case.get('dataset')!='google-research-datasets/mbpp': raise ValueError('wrong code dataset')
        if group=='long' and case.get('dataset')!='long': raise ValueError('wrong long dataset')
        if not isinstance(case.get('id'),str) or not case['id']: raise ValueError('invalid case id')
        selected.append(case)
    ids=[x['id'] for x in selected]
    if not ids or len(ids)!=len(set(ids)): raise ValueError('invalid or duplicate case ids')
    return selected


def _validate(row,lookup,identity,seen,generation):
    allowed=_FIELDS|(_THINKING_FIELDS if generation=='thinking-sampled-v1' else set())
    if not isinstance(row,dict) or not _FIELDS.issubset(row) or not set(row).issubset(allowed): raise ValueError('invalid row schema')
    name=row['id']
    if not isinstance(name,str) or name not in lookup: raise ValueError('unknown task id')
    if name in seen: raise ValueError('duplicate task id')
    if row['identity']!=identity: raise ValueError('identity mismatch')
    if row['dataset']!=lookup[name].get('dataset','dev'): raise ValueError('dataset mismatch')
    if row['status'] not in ('pass','fail','unsupported') or not isinstance(row['response'],str): raise ValueError('invalid result')
    if type(row['truncated']) is not bool: raise ValueError('invalid truncated')
    if row['reason'] not in (None,'timeout'): raise ValueError('invalid reason')
    limit=row['generation_limit']
    maximum=262144 if generation=='thinking-sampled-v1' else 512
    if limit is not None and (type(limit) is not int or not 1<=limit<=maximum): raise ValueError('invalid generation limit')
    if 'raw_text' in row and not isinstance(row['raw_text'],str): raise ValueError('invalid raw text')
    if 'stop_reason' in row and row['stop_reason'] not in ('eog','length','incomplete'): raise ValueError('invalid stop reason')
    if 'seed' in row and (type(row['seed']) is not int or not 0<=row['seed']<2**32): raise ValueError('invalid seed')
    if 'sampling' in row and row['sampling']!={'temperature':1.0,'top_p':0.95,'top_k':64}: raise ValueError('invalid sampling')
    if 'enable_thinking' in row and row['enable_thinking'] is not True: raise ValueError('invalid thinking setting')
    seen.add(name)


def recover(path,group,cases,run_id,expect_sha256,*,report=None,apply=False,generation='chat-no-thinking-v1'):
    path=Path(path)
    if group not in _GROUPS or path.name!=group+'.jsonl': raise ValueError('evaluation group and filename mismatch')
    if not isinstance(run_id,str) or not run_id: raise ValueError('missing run id')
    if not re.fullmatch(r'[0-9a-f]{64}',expect_sha256): raise ValueError('invalid sha256')
    cases=_cases(group,cases); lookup={x['id']:x for x in cases}; identity=expected_identity(run_id,cases,generation=generation)
    raw=path.read_bytes()
    if _hash(raw)!=expect_sha256: raise ValueError('sha256 mismatch')
    rows=[]; seen=set(); invalid=[]
    for number,line in enumerate(raw.splitlines(),1):
        try: row=_json(line.decode('utf-8'))
        except (UnicodeDecodeError,json.JSONDecodeError): invalid.append(number); continue
        _validate(row,lookup,identity,seen,generation); rows.append(row)
    source='salvage'
    if report is not None:
        if not isinstance(report,dict) or not isinstance(report.get(group),dict): raise ValueError('invalid group report')
        item=report[group]
        if item.get('complete') is True:
            reported=item.get('rows')
            if not isinstance(reported,list): raise ValueError('invalid report rows')
            report_seen=set()
            for row in reported: _validate(row,lookup,identity,report_seen,generation)
            if report_seen!=set(lookup) or any(row['status'] not in ('pass','fail') for row in reported): raise ValueError('incomplete report')
            report_map={x['id']:x for x in reported}
            if any(report_map[x['id']]!=x for x in rows): raise ValueError('report conflict with valid row')
            rows=reported; seen=report_seen; source='report'
    ordered={x['id']:x for x in rows}
    rows=[ordered[x['id']] for x in cases if x['id'] in ordered]
    missing=[x['id'] for x in cases if x['id'] not in seen]
    encoded=b''.join((json.dumps(row,ensure_ascii=False)+'\n').encode('utf-8') for row in rows)
    result={'group':group,'identity':identity,'sha256':expect_sha256,'source':source,'valid_count':len(rows),'invalid_lines':invalid,'missing_ids':missing,'recovered_sha256':_hash(encoded),'applied':False}
    if not apply: return result
    # 이미 존재하는 백업은 절대 덮어쓰지 않는다. 호출자는 실행 중지가 완료됐음을 보장한다.
    backup=path.with_name(path.name+'.before-recovery.'+expect_sha256+'.bak')
    with backup.open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    if _hash(backup.read_bytes())!=expect_sha256: raise ValueError('backup sha256 mismatch')
    name=None
    try:
        with tempfile.NamedTemporaryFile(mode='wb',dir=path.parent,prefix=path.name+'.recovery.',suffix='.tmp',delete=False) as out:
            name=out.name; out.write(encoded); out.flush(); os.fsync(out.fileno())
        if _hash(path.read_bytes())!=expect_sha256: raise ValueError('target sha256 changed during recovery')
        os.replace(name,path); name=None
    finally:
        if name is not None: Path(name).unlink(missing_ok=True)
    result.update({'backup':str(backup),'applied':True})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',type=Path); p.add_argument('--group',choices=sorted(_GROUPS),required=True)
    p.add_argument('--cases',type=Path,required=True); p.add_argument('--run-id',required=True)
    p.add_argument('--expect-sha256',required=True); p.add_argument('--report',type=Path)
    p.add_argument('--generation',choices=sorted(_GENERATIONS),default='chat-no-thinking-v1')
    p.add_argument('--apply',action='store_true'); p.add_argument('--job-stopped',action='store_true')
    args=p.parse_args()
    if args.apply and not args.job_stopped: p.error('--apply requires --job-stopped; caller must stop the job')
    cases=_json(args.cases.read_text(encoding='utf-8')); selected=_cases(args.group,cases)
    if len(selected)!={'math':100,'code':100,'dev':24,'long':20}[args.group]: raise ValueError('unexpected group case count')
    report=_json(args.report.read_text(encoding='utf-8')) if args.report else None
    print(json.dumps(recover(args.target,args.group,cases,args.run_id,args.expect_sha256,report=report,apply=args.apply,generation=args.generation),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
