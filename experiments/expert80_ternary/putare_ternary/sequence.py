"""전체 causal 문맥과 입력 범위 검증."""
import hashlib
import json
import torch


def full_sequence(row, trace_id, model):
    # 2026-11-12: 독립 블록은 앞선 문맥과 gradient를 잃으므로 예제 전체를 한 번에 처리한다.
    size = len(row['input_ids'])
    if size < 2 or any(len(row[key]) != size for key in ('attention_mask', 'loss_mask')):
        raise ValueError('invalid or inconsistent trace lengths')
    config = getattr(model, 'config', None)
    if config is None and hasattr(model, 'base'):
        config = model.base.config
    config = getattr(config, 'text_config', config)
    maximum = getattr(config, 'max_position_embeddings', None)
    if not isinstance(maximum, int) or maximum <= 0:
        raise ValueError('model maximum context is unavailable')
    if size > maximum:
        raise ValueError(f'sequence length {size} exceeds model maximum context {maximum}')
    coverage = hashlib.sha256(json.dumps({key: row[key] for key in ('input_ids', 'attention_mask', 'loss_mask')}, separators=(',', ':')).encode()).hexdigest()
    return {**row, 'trace_id': trace_id, 'start': 0, 'end': size, 'coverage_hash': coverage}


def _causal_model(model):
    return getattr(model, 'base', model)


def decoder_hidden(model, input_ids, attention_mask=None):
    # 2026-11-12: decoder는 전체 문맥을 한 번에 처리하여 장거리 의존성을 유지한다.
    return _causal_model(model).model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state


def head_logits(model, hidden):
    # 2026-11-12: Gemma4 forward와 동일한 dtype과 연산 순서로 softcap을 적용한다.
    base = _causal_model(model)
    logits = base.lm_head(hidden)
    cap = getattr(base.config, 'final_logit_softcapping', None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits


def token_slices(length, size):
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError('lm_head_token_chunk_size must be a positive integer')
    return (slice(start, min(start + size, length)) for start in range(0, length, size))
