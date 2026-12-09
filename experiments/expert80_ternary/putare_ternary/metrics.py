"""Exact full-vocabulary metrics using bounded FP32 vocabulary chunks."""
import torch


def full_vocabulary_metrics(teacher, student, labels, mask, chunk_size=4096):
    # 2026-11-12: 어휘 축을 나눠 log-sum-exp 정규화와 KL을 계산해 전체 FP32 logits 복사를 피한다.
    if teacher.shape != student.shape or teacher.shape[:-1] != labels.shape or labels.shape != mask.shape:
        raise ValueError('incompatible logits, labels or mask')
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    vocabulary = teacher.shape[-1]
    valid = mask.reshape(-1).bool()
    targets = labels.reshape(-1)[valid].long()
    count = targets.numel()
    if not count or (targets < 0).any() or (targets >= vocabulary).any():
        raise ValueError('invalid or empty target tokens')
    t = teacher.reshape(-1, vocabulary)
    s = student.reshape(-1, vocabulary)
    logzt = torch.full((count,), -torch.inf, device=t.device)
    logzs = torch.full_like(logzt, -torch.inf)
    best_t = torch.full_like(logzt, -torch.inf)
    best_s = torch.full_like(logzt, -torch.inf)
    arg_t = torch.zeros(count, device=t.device, dtype=torch.long)
    arg_s = torch.zeros_like(arg_t)
    target_t = torch.zeros_like(logzt)
    target_s = torch.zeros_like(logzt)
    for start in range(0, vocabulary, chunk_size):
        stop = min(start + chunk_size, vocabulary)
        a = t[:, start:stop][valid].float()
        b = s[:, start:stop][valid].float()
        logzt = torch.logaddexp(logzt, torch.logsumexp(a, -1))
        logzs = torch.logaddexp(logzs, torch.logsumexp(b, -1))
        ma, ia = a.max(-1)
        mb, ib = b.max(-1)
        arg_t = torch.where(ma > best_t, ia + start, arg_t)
        arg_s = torch.where(mb > best_s, ib + start, arg_s)
        best_t, best_s = torch.maximum(best_t, ma), torch.maximum(best_s, mb)
        belongs = (targets >= start) & (targets < stop)
        local = (targets - start).clamp(0, stop - start - 1).unsqueeze(-1)
        target_t = torch.where(belongs, a.gather(-1, local).squeeze(-1), target_t)
        target_s = torch.where(belongs, b.gather(-1, local).squeeze(-1), target_s)
    kl = torch.zeros_like(logzt)
    for start in range(0, vocabulary, chunk_size):
        a = t[:, start:start + chunk_size][valid].float()
        b = s[:, start:start + chunk_size][valid].float()
        logp = a - logzt[:, None]
        kl += (logp.exp() * (logp - (b - logzs[:, None]))).sum(-1)
    teacher_nll = (logzt - target_t).mean().item()
    student_nll = (logzs - target_s).mean().item()
    return {'kl': kl.mean().item(), 'teacher_nll': teacher_nll, 'student_nll': student_nll,
            'delta_nll': student_nll - teacher_nll, 'top1_agreement': (arg_t == arg_s).float().mean().item(),
            'teacher_top1': (arg_t == targets).float().mean().item(),
            'student_top1': (arg_s == targets).float().mean().item(), 'tokens': count}


def normalized_mse(reference, actual, mask):
    # 2026-11-12: 활성 token만 비교해 padding이 전문가 출력 오차를 희석하지 않게 한다.
    if reference.shape != actual.shape or mask.shape != reference.shape[:-1] or not mask.bool().any():
        raise ValueError('invalid expert outputs or mask')
    a = reference[mask.bool()].float()
    b = actual[mask.bool()].float()
    denominator = a.square().sum()
    if denominator == 0:
        raise ValueError('reference expert output has zero energy')
    return ((a-b).square().sum() / denominator).item()
