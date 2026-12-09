"""교사 응답 생성 조건과 품질 판정의 재현 가능한 계약."""
import hashlib
import json


def validate_trace_policy(generation, quality):
    # 2026-11-13: 누락된 설정으로 다른 모델 동작이 묵시적으로 선택되지 않게 한다.
    expected = {'enable_thinking', 'do_sample', 'temperature', 'top_p', 'top_k', 'seed'}
    if not isinstance(generation, dict) or set(generation) != expected:
        raise ValueError('teacher_generation must explicitly define the generation profile')
    if generation['enable_thinking'] is not True or generation['do_sample'] is not True:
        raise ValueError('teacher_generation requires thinking and sampling')
    if (generation['temperature'], generation['top_p'], generation['top_k']) != (1.0, 0.95, 64):
        raise ValueError('teacher_generation must use the pinned Google sampling profile')
    seed = generation['seed']
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
        raise ValueError('teacher_generation seed must be a nonnegative 63-bit integer')
    if not isinstance(quality, dict) or set(quality) != {'version', 'min_line_chars', 'min_consecutive_lines', 'require_eos'}:
        raise ValueError('trace_quality must explicitly define the quality profile')
    if quality['version'] != 'exact_line_repeat_v1' or quality['require_eos'] is not True:
        raise ValueError('unsupported trace_quality profile')
    for key, minimum in (('min_line_chars', 1), ('min_consecutive_lines', 2)):
        value = quality[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise ValueError('invalid trace_quality threshold: ' + key)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def item_seed(seed, split, number):
    return int(_digest({'seed': seed, 'split': split, 'index': number})[:15], 16)


def trace_fingerprint(generation, quality, prompt, split, number):
    return _digest({'teacher_generation': generation, 'trace_quality': quality,
                    'prompt': prompt, 'split': split, 'index': number})


def source_row_fingerprint(row):
    return _digest(row)


def assess_trace_quality(trace, tokenizer, policy):
    # 2026-11-13: 원문을 바꾸지 않고 긴 동일 줄이 연속 반복되는 경우 전체 응답을 제외한다.
    # 휴리스틱이므로 짧은 줄, 의미만 같은 반복은 탐지하지 못할 수 있다.
    text = tokenizer.decode(trace['input_ids'][trace['prompt_tokens']:], skip_special_tokens=False)
    previous, streak, longest = None, 0, 0
    for line in text.splitlines():
        line = ' '.join(line.split())
        if len(line) < policy['min_line_chars']:
            previous, streak = None, 0
        elif line == previous:
            streak += 1
        else:
            previous, streak = line, 1
        longest = max(longest, streak)
    reasons = []
    if longest >= policy['min_consecutive_lines']:
        reasons.append('repeated_lines')
    if policy['require_eos'] and trace.get('eos_reached') is not True:
        reasons.append('missing_eos')
    return {'accepted': not reasons, 'reasons': reasons, 'max_consecutive_lines': longest}


def select_traces(traces):
    return [trace for trace in traces if trace.get('accepted') is True]
