"""고정 데이터와 재개 가능한 CPU 안전 평가 도구. 모델 실행은 호출자가 명시한다."""
import ast
import hashlib
import json
import operator
import re
import unicodedata
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def check_disjoint(groups):
    seen={}
    for group, rows in groups.items():
        for row in rows:
            norm=' '.join(row['prompt'].casefold().split())
            if not norm: raise ValueError('empty prompt')
            if norm in seen: raise ValueError(f'prompt overlap: {seen[norm]} and {group}')
            seen[norm]=group


def validate_heldout_disjoint(groups, records):
    def normalized(prompt):
        return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())

    training = {normalized(row["prompt"]) for name in ("calibration", "distill") for row in groups[name]}
    for row in records:
        lcb_problem = row.get("lcb_problem") or {}
        prompts = (row["prompt"], lcb_problem.get("question_content"))
        if any(normalized(prompt) in training for prompt in prompts if prompt):
            raise ValueError(f"held-out benchmark overlaps training: {row['id']}")


def _num(s):
    s=str(s).split('####')[-1].replace(',','')
    nums=re.findall(r'[-+]?\d+(?:\.\d+)?',s)
    return float(nums[-1]) if nums else None


def grade_math(answer, expected):
    a,b=_num(answer),_num(expected)
    return a is not None and b is not None and abs(a-b) <= 1e-9 * max(1,abs(b))


class Unsupported(Exception): pass


def _expr(node, env, funcs, budget):
    budget[0]-=1
    if budget[0]<0: raise Unsupported()
    if isinstance(node,ast.Constant) and type(node.value) in (int,float,str,bool,type(None)):
        if isinstance(node.value,str) and len(node.value)>10000: raise Unsupported()
        if isinstance(node.value,int) and abs(node.value)>10**9: raise Unsupported()
        return node.value
    if isinstance(node,(ast.List,ast.Tuple)):
        if len(node.elts)>1000: raise Unsupported()
        vals=[_expr(x,env,funcs,budget) for x in node.elts]
        return vals if isinstance(node,ast.List) else tuple(vals)
    if isinstance(node,ast.Name) and node.id in env: return env[node.id]
    if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.USub,ast.UAdd,ast.Not):
        x=_expr(node.operand,env,funcs,budget); return {ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_}[type(node.op)](x)
    if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.FloorDiv,ast.Mod):
        a=_expr(node.left,env,funcs,budget); b=_expr(node.right,env,funcs,budget)
        if type(a) not in (int,float) or type(b) not in (int,float) or abs(a)>10**9 or abs(b)>10**9: raise Unsupported()
        v={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}[type(node.op)](a,b)
        if abs(v)>10**12: raise Unsupported()
        return v
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in funcs and not node.keywords:
        fn=funcs[node.func.id]
        args=[_expr(x,env,funcs,budget) for x in node.args]
        if len(args)!=len(fn.args.args): raise Unsupported()
        local=dict(zip((x.arg for x in fn.args.args),args))
        return _expr(fn.body[0].value,local,funcs,budget)
    if isinstance(node,ast.Compare) and len(node.ops)==1 and type(node.ops[0]) in (ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE):
        a=_expr(node.left,env,funcs,budget); b=_expr(node.comparators[0],env,funcs,budget)
        return {ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}[type(node.ops[0])](a,b)
    raise Unsupported()


def grade_code(code, tests):
    try:
        match=re.search(r'```(?:python)?\s*\n(.*?)```',code,re.S|re.I)
        if match: code=match.group(1)
        if len(code)>20000: return 'unsupported'
        tree=ast.parse(code); funcs={}
        for fn in tree.body:
            if not isinstance(fn,ast.FunctionDef) or fn.decorator_list or fn.returns or fn.args.defaults or fn.args.kw_defaults or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs or len(fn.body)!=1 or not isinstance(fn.body[0],ast.Return): raise Unsupported()
            funcs[fn.name]=fn
        if not funcs or not tests: raise Unsupported()
        for test in tests:
            if 'expression' in test:
                expr=ast.parse(test['expression'],mode='eval').body
                actual=_expr(expr,{},funcs,[1000]); passed=actual==test['expected']
            else:
                assertion=ast.parse(test).body
                if len(assertion)!=1 or not isinstance(assertion[0],ast.Assert): raise Unsupported()
                passed=bool(_expr(assertion[0].test,{},funcs,[1000]))
            if not passed: return 'fail'
        return 'pass'
    except (Unsupported,SyntaxError,ValueError,TypeError,ArithmeticError,RecursionError,KeyError,MemoryError): return 'unsupported'


def _load(spec):
    from datasets import load_dataset
    kw={'split':spec['split'],'revision':spec['revision'],'token':False}
    if 'data_files' in spec:
        kw['data_files']=spec['data_files']
        # datasets의 기본 split 검사는 단일 shard를 전체 데이터셋 크기와 비교한다.
        if isinstance(spec['data_files'],str) and re.search(r'-\d+-of-\d+\.parquet$',spec['data_files']):
            kw['verification_mode']='no_checks'
    rows=load_dataset(spec['repo'],spec.get('name'),**kw)
    start=spec.get('offset',0); end=start+spec['limit']
    if len(rows)<end: raise ValueError('dataset shorter than pinned range')
    return [rows[i] for i in range(start,end)]


def encode_prompt(tokenizer, prompt):
    return list(tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=True,
                                              return_dict=False))


def _prompt_tokens(tokenizer, prompt):
    return len(encode_prompt(tokenizer,prompt))


def long_cases(tokenizer):
    cases=[]
    for i in range(20):
        target=18000+i*317
        fact=f'Record K{i:02d} has code {target}.\n'
        suffix=f'\nWhat is the code for record K{i:02d}? Reply with only the number.'
        filler='Archive entry: ordinary files are stored on shelves.\n'
        # 항상 질문과 정답 기록을 보존하면서 실제 tokenizer 길이를 기준으로 채운다.
        core=fact+filler*220
        lo,hi=0,len(core)
        while lo<hi:
            mid=(lo+hi)//2
            if _prompt_tokens(tokenizer,core[:mid]+suffix)<1024: lo=mid+1
            else: hi=mid
        prompt=core[:lo]+suffix
        if _prompt_tokens(tokenizer,prompt)!=1024 or fact not in prompt: raise ValueError('cannot construct 1024-token case')
        cases.append({'id':f'long:{i:02d}','kind':'math','dataset':'long','prompt':prompt,'expected':target,'input_tokens':1024})
    return cases


def _opencode_tests(raw):
    """원본의 전체 테스트를 보존하고 각 테스트에 실행 가능한 assert가 있는지 확인한다."""
    if raw is None:
        return None,'unit_tests_missing'
    if not isinstance(raw,str):
        return None,'unit_tests_invalid_json'
    try:
        tests=json.loads(raw)
    except (ValueError,TypeError):
        return None,'unit_tests_invalid_json'
    if not isinstance(tests,list):
        return None,'unit_tests_invalid_suite'
    if not tests:
        return None,'unit_tests_empty_suite'
    for test in tests:
        if not isinstance(test,str) or not test.strip():
            return None,'unit_tests_invalid_entry'
        try:
            tree=ast.parse(test)
        except (SyntaxError,ValueError,TypeError,MemoryError,RecursionError):
            return None,'unit_tests_invalid_syntax'
        if not any(isinstance(node,ast.Assert) for node in ast.walk(tree)):
            return None,'unit_tests_missing_assert'
    return tests,None


def build_data(tokenizer, config, dev_fixture, output_dir, loader=None, *, include_legacy_final=True):
    config=json.loads(Path(config).read_text(encoding='utf-8')) if not isinstance(config,dict) else config
    load=loader or _load; groups={}
    for section, key in [('calibration','calibration'),('distill','train')]:
        rows=[]
        for spec in config['data'][key]:
            data=load(spec)
            if len(data)!=spec['limit']: raise ValueError('incorrect dataset count')
            for i,item in enumerate(data):
                row={'id':f"{section}:{spec['repo']}:{spec.get('offset',0)+i}", 'kind':spec['domain'], 'dataset':spec['repo'], 'prompt':item[spec['prompt_field']], 'reference':item[spec['answer_field']]}
                if spec['domain']=='code' and item.get('test_list'):
                    row['tests']=item['test_list']
                    row['test_setup_code']=item.get('test_setup_code','')
                elif spec['domain']=='code' and spec['repo']=='nvidia/OpenCodeInstruct':
                    tests,reason=_opencode_tests(item.get('unit_tests'))
                    if reason is None:
                        row['tests']=tests
                    else:
                        row['test_exclusion_reason']=reason
                rows.append(row)
        groups[section]=rows
    if len(groups['calibration'])!=64 or len(groups['distill'])!=512: raise ValueError('expected 64 calibration and 512 distill examples')
    if include_legacy_final:
        final=[]
        for repo in ('openai/gsm8k','google-research-datasets/mbpp'):
            source=next(x for x in config['data']['train'] if x['repo']==repo)
            spec={**source,'split':'test','offset':0,'limit':100}
            for i,row in enumerate(load(spec)):
                case={'id':f'{repo}:test:{i}','kind':source['domain'],'dataset':repo,'prompt':row[source['prompt_field']]}
                if source['domain']=='math': case['expected']=row['answer']
                else:
                    case['tests']=row['test_list']
                    case['test_setup_code']=row.get('test_setup_code','')
                final.append(case)
        if len(final)!=200: raise ValueError('expected 100 examples per final dataset')
        groups['final']=final
    groups['dev']=json.loads(Path(dev_fixture).read_text(encoding='utf-8')) if not isinstance(dev_fixture,list) else dev_fixture
    if len(groups['dev'])!=24: raise ValueError('expected 24 dev cases')
    groups['long']=long_cases(tokenizer)
    check_disjoint(groups)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    for name,rows in groups.items(): (out/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'config_hash':_digest(config),'group_hashes':{k:_digest(v) for k,v in groups.items()},'dataset_specs':config['data'],'tokenizer':getattr(tokenizer,'name_or_path',None)}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return groups,manifest


def _resume(path, identity):
    if not path.exists(): return []
    raw=path.read_bytes(); parts=raw.splitlines(keepends=True); rows=[]; valid_end=0
    for index,line in enumerate(parts):
        try:
            item=json.loads(line.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if index != len(parts)-1 or line.endswith(b'\n'): raise ValueError('corrupt completed report line')
            break
        if item.get('identity') != identity: raise ValueError('report identity mismatch')
        rows.append(item); valid_end+=len(line)
    if valid_end<len(raw):
        with path.open('r+b') as f: f.truncate(valid_end)
    elif raw and not raw.endswith(b'\n'):
        with path.open('ab') as f: f.write(b'\n')
    return rows


def score_cases(cases, output, run_id, generate, code_grader=None):
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    identity=_digest({'run_id':run_id,'cases':cases,'scoring':'wasi-v1' if code_grader is not None else 'ast-v1','generation':'thinking-sampled-v1'})
    rows=_resume(path,identity)
    if len({r['id'] for r in rows})!=len(rows) or any(r['id'] not in {c['id'] for c in cases} for r in rows): raise ValueError('invalid resume report')
    done={x['id'] for x in rows}
    with path.open('a',encoding='utf-8') as f:
        for case in cases:
            if case['id'] in done: continue
            generated=generate(case['prompt'],case.get('max_new_tokens',262144))
            text=generated['text'] if isinstance(generated,dict) else generated
            truncated=generated.get('truncated',False) if isinstance(generated,dict) else False
            reason=None
            if case['kind']=='math': status='pass' if grade_math(text,case['expected']) else 'fail'
            elif case['kind']=='code':
                tests=case['tests']
                if tests and isinstance(tests[0],dict): tests=[{'expression':case['function']+'('+','.join(repr(x) for x in t['args'])+')','expected':t['expected']} for t in tests]
                if code_grader is None: status=grade_code(text,tests)
                else:
                    match=re.search(r'```(?:python)?\s*\n(.*?)```',text,re.S|re.I)
                    code=match.group(1) if match else text
                    assertions=[('assert '+x['expression']+' == '+repr(x['expected'])) if isinstance(x,dict) else x for x in tests]
                    if case.get('test_setup_code'): assertions.insert(0,case['test_setup_code'])
                    status=code_grader.grade(code,assertions)
                if status=='timeout': status='fail'; reason='timeout'
                elif status=='unsupported' and truncated and code_grader is None:
                    try: ast.parse(text)
                    except SyntaxError: status='fail'
            else: raise ValueError('unknown case kind')
            item={'identity':identity,'id':case['id'],'dataset':case.get('dataset','dev'),'status':status,'response':text,'truncated':truncated,'reason':reason, 'generation_limit':generated.get('generation_limit') if isinstance(generated,dict) else None}
            if isinstance(generated,dict):
                for key in ('raw_text','stop_reason','seed','sampling','enable_thinking'):
                    if key in generated: item[key]=generated[key]
            f.write(json.dumps(item,ensure_ascii=False)+'\n'); f.flush(); rows.append(item)
    return rows


def _context_limit(model):
    config=getattr(model,'config',None)
    text=getattr(config,'text_config',config)
    value=getattr(text,'max_position_embeddings',262144)
    return int(value) if isinstance(value,int) and value>0 else 262144


def _case_seed(seed,case_id):
    return (int(seed)+int.from_bytes(hashlib.sha256(case_id.encode('utf-8')).digest()[:4],'big')) % (2**32)


def _final_text(raw):
    if '<|channel>thought' in raw:
        if '<channel|>' not in raw:
            return ''
        raw=raw.rsplit('<channel|>',1)[1]
    if '<|channel>final' in raw:
        raw=raw.rsplit('<|channel>final',1)[1]
    return raw.replace('<end_of_turn>','').replace('<eos>','').strip()


def _generate(model,tokenizer,prompt,max_new_tokens,seed=42):
    import torch
    ids=encode_prompt(tokenizer,prompt)
    max_new_tokens=min(max_new_tokens,_context_limit(model)-len(ids)-1)
    if max_new_tokens<1: raise ValueError('prompt leaves no generation capacity')
    device=next(model.parameters()).device
    inputs={'input_ids':torch.tensor([ids],dtype=torch.long,device=device), 'attention_mask':torch.ones((1,len(ids)),dtype=torch.long,device=device)}
    torch.manual_seed(seed)
    with torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=True,temperature=1.0,top_p=0.95,top_k=64)
    if output.ndim!=2 or output.shape[0]!=1 or output.shape[1]<=len(ids) or output[0,:len(ids)].tolist()!=ids:
        raise ValueError('invalid teacher generation output')
    if output.shape[1]>len(ids)+max_new_tokens:
        raise ValueError('generation exceeded token limit')
    reply=output[0,inputs['input_ids'].shape[1]:]
    eos=getattr(getattr(model,'generation_config',None),'eos_token_id',None)
    if eos is None: eos=tokenizer.eos_token_id
    eos_ids=set(eos if isinstance(eos,(list,tuple)) else [eos])
    ended=int(reply[-1]) in eos_ids
    raw=tokenizer.decode(reply.tolist(),skip_special_tokens=False)
    stop_reason='eog' if ended else ('length' if len(reply)==max_new_tokens else 'incomplete')
    return {'text':_final_text(raw),'raw_text':raw,'token_ids':output[0].tolist(),
            'truncated':not ended,'stop_reason':stop_reason,
            'generation_limit':max_new_tokens,'seed':seed,
            'sampling':{'temperature':1.0,'top_p':0.95,'top_k':64},'enable_thinking':True}


def score(model,tokenizer,cases,output,run_id,code_grader=None):
    rows=score_cases(cases,output,run_id,lambda p,n:_generate(model,tokenizer,p,n,_case_seed(42,p)),code_grader=code_grader)
    counts={key:sum(x['status']==key for x in rows) for key in ('pass','fail','unsupported')}
    counts['truncated']=sum(bool(x.get('truncated')) for x in rows)
    counts['timeout']=sum(x.get('reason')=='timeout' for x in rows)
    complete=len(rows)==len(cases) and counts['pass']+counts['fail']==len(rows)
    return {'rows':rows,'counts':counts,'complete':complete,
            'accuracy':counts['pass']/len(rows) if complete and rows else None}


def generate_teacher(model,tokenizer,cases,output,run_id,max_new_tokens=262144,seed=42,code_grader=None):
    if not isinstance(max_new_tokens,int) or max_new_tokens<1: raise ValueError('generation limit must be positive')
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    identity=_digest({'run_id':run_id,'cases':cases,'max_new_tokens':max_new_tokens,'seed':seed,
                      'generation':'thinking-sampled-v1','code_grading':'wasi' if code_grader else 'safe-ast'})
    rows=_resume(path,identity)
    done={r['id'] for r in rows}
    if len(done)!=len(rows) or not done.issubset({c['id'] for c in cases}): raise ValueError('invalid teacher results')
    with path.open('a',encoding='utf-8') as f:
        for case in cases:
            if case['id'] in done: continue
            prompt_len=len(encode_prompt(tokenizer,case['prompt']))
            generated=_generate(model,tokenizer,case['prompt'],max_new_tokens,_case_seed(seed,case['id']))
            ids=generated.pop('token_ids')
            status='unverified'
            if case['kind']=='math' and case.get('reference') is not None:
                status='pass' if grade_math(generated['text'],case['reference']) else 'fail'
            elif case['kind']=='code' and case.get('tests'):
                tests=case['tests']
                if code_grader is None:
                    status=grade_code(generated['text'],tests)
                else:
                    match=re.search(r'```(?:python)?\s*\n(.*?)```',generated['text'],re.S|re.I)
                    code=match.group(1) if match else generated['text']
                    assertions=list(tests)
                    if case.get('test_setup_code'): assertions.insert(0,case['test_setup_code'])
                    status=code_grader.grade(code,assertions)
            row={'identity':identity,'id':case['id'],'input_ids':ids,'loss_mask':[0]*prompt_len+[1]*(len(ids)-prompt_len),
                 'status':status,'usable':status=='pass' and not generated['truncated'],**generated}
            f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); rows.append(row)
    return rows


def quality_gate(baseline,candidate,max_drop):
    if isinstance(baseline,dict): baseline=baseline['rows']
    if isinstance(candidate,dict): candidate=candidate['rows']
    a={r['id']:r['status'] for r in baseline}; b={r['id']:r['status'] for r in candidate}
    if not a or len(a)!=len(baseline) or len(b)!=len(candidate) or a.keys()!=b.keys(): raise ValueError('mismatched quality cases')
    if any(x not in ('pass','fail') for x in [*a.values(),*b.values()]): raise ValueError('unscored cases')
    base=sum(x=='pass' for x in a.values())/len(a); result=sum(x=='pass' for x in b.values())/len(b)
    return {'passed':base-result<=max_drop,'baseline_accuracy':base,'candidate_accuracy':result,'drop':base-result,'max_drop':max_drop,'count':len(a)}
