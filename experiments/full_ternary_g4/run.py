"""Putare 18의 Colab 실행 흐름과 FP32 스케일 학습."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import torch


ASSETS = Path(__file__).resolve().parent / "assets"
HEAD_CHUNK = 16
DUST_RECIPE = {"nrep": 2, "draws": 2, "sigma": 0.01, "lr": 0.001, "momentum": 0.9}
SEED = 42
DUST_EXECUTION = {"physical_draw_batch_size": 2, "capture_memory_budget": 256 * 1024**2,
                  "credit_mode": "same_token"}
DEPTH_DUST_SCHEDULE = "depth10_prefix"
GOOGLE_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
HELDOUT_SHA256 = "d402380ad1e4c104143721427fe99d07e0cabb0389f0c28f080991d71f7f3ca6"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(value):
    serial = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(serial).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def assert_same_run(path, identity):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"run identity changed: {path}")
    else:
        save_json(path, identity)


def validate_pre_dust_resume(root, identity, case, data_eval):
    """고장난 첫 Dust 추정의 입력 lineage를 검증하고 완료된 GPTQ를 재사용한다."""
    root = Path(root)
    old = json.loads((root / "run-identity.json").read_text(encoding="utf-8"))
    allowed = {"run.py", "dust_distill.py"}
    old_sources = old.get("sources", {})
    new_sources = identity.get("sources", {})
    if (old.get("mode") != "pilot" or old.get("method") != "dust"
            or old_sources.keys() != new_sources.keys()
            or {k: v for k, v in old.items() if k != "sources"} !=
               {k: v for k, v in identity.items() if k != "sources"}
            or any(old_sources[k] != new_sources[k] for k in old_sources if k not in allowed)):
        raise ValueError("pre-Dust identity mismatch")
    if any(root.glob("*distill*.pt")) or any(root.glob("best*scales*.pt")):
        raise ValueError("pre-Dust resume refused: optimizer checkpoint exists")
    phase = root / "phase-metrics"
    gptq_phase = json.loads((phase / "gptq.json").read_text(encoding="utf-8"))
    dust_phase = json.loads((phase / "dust.json").read_text(encoding="utf-8"))
    if gptq_phase.get("status") != "complete" or dust_phase.get("status") != "failed":
        raise ValueError("pre-Dust resume requires completed GPTQ and failed Dust")
    if json.loads((root / "data-identity.json").read_text(encoding="utf-8")) != {"pilot_case": case}:
        raise ValueError("pre-Dust pilot case mismatch")
    key = signature(old)
    rows = [json.loads(line) for line in (root / "calibration.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = data_eval._digest({"run_id": key, "cases": [case],
                                  "max_new_tokens": old["teacher_max_new_tokens"], "seed": old["seed"],
                                  "generation": "thinking-sampled-v1", "code_grading": "safe-ast"})
    if (len(rows) != 1 or rows[0].get("id") != case["id"] or rows[0].get("identity") != expected
            or rows[0].get("usable") is not True or rows[0].get("status") != "pass"
            or rows[0].get("stop_reason") != "eog"):
        raise ValueError("pre-Dust teacher trace mismatch")
    traces = {"calibration": signature(rows), "train": signature(rows)}
    if json.loads((root / "trace-digests.json").read_text(encoding="utf-8")) != traces:
        raise ValueError("pre-Dust trace digest mismatch")
    if load_tensor(root / "teacher-cache" / "0000.pt").get("trace_sha256") != signature(rows[0]):
        raise ValueError("pre-Dust teacher cache mismatch")
    q = root / "gptq"
    expected_layers = {f"layer-{i:03d}.pt" for i in range(30)}
    if {f.name for f in q.glob("layer-*.pt")} != expected_layers:
        raise ValueError("pre-Dust GPTQ layer inventory mismatch")
    expected_manifest = {"format": "putare_dense_h64_g64_v1", "model_layers": 30, "quantized_layers": 30}
    if load_tensor(q / "manifest.pt") != expected_manifest or not (q / "tied.pt").is_file():
        raise ValueError("pre-Dust GPTQ manifest mismatch")
    expected_identity = {"identity": signature({"run": key, "calibration": rows}),
                         "quantized_layers": 30, "format": "putare_dense_h64_g64_v1"}
    if load_tensor(q / "identity.pt") != expected_identity:
        raise ValueError("pre-Dust GPTQ identity mismatch")
    record = {"source_identity": old, "resume_identity": identity,
              "gptq": gptq_phase, "failed_dust": dust_phase, "trace_digests": traces}
    assert_same_run(root / "resume-history" / f"pre-dust-{signature(record)}.json", record)
    return key, rows


def reuse_verified_pilot_trace(source, teacher, case, data_eval):
    """Reuse only a complete teacher trace, retaining the original run identity."""
    source = Path(source)
    previous = json.loads((source / "run-identity.json").read_text(encoding="utf-8"))
    if previous.get("mode") != "pilot" or previous.get("teacher") != teacher or previous.get("seed") != SEED:
        raise ValueError("pilot teacher identity mismatch")
    if json.loads((source / "data-identity.json").read_text(encoding="utf-8")) != {"pilot_case": case}:
        raise ValueError("pilot case mismatch")
    rows = [json.loads(line) for line in (source / "calibration.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 1:
        raise ValueError("pilot trace must have exactly one response")
    row = rows[0]
    expected = data_eval._digest({"run_id": signature(previous), "cases": [case],
                                  "max_new_tokens": previous["teacher_max_new_tokens"], "seed": SEED,
                                  "generation": "thinking-sampled-v1", "code_grading": "safe-ast"})
    if (row.get("id") != case["id"] or row.get("identity") != expected or row.get("sampling") != GOOGLE_SAMPLING
            or row.get("seed") != data_eval._case_seed(SEED, case["id"]) or row.get("enable_thinking") is not True
            or row.get("usable") is not True or row.get("status") != "pass" or row.get("stop_reason") != "eog"):
        raise ValueError("pilot trace contract mismatch")
    digests = json.loads((source / "trace-digests.json").read_text(encoding="utf-8"))
    if digests != {"calibration": signature(rows), "train": signature(rows)}:
        raise ValueError("pilot trace checksum mismatch")
    trace_tensors(row, "cpu")
    return row


def save_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.partial")
    with tmp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def loss_terms(logits, indices, prob, mask):
    """교사 top-k 외 확률질량을 별도 범주로 계산한다."""
    scores = logits[mask].float()
    idx = indices[mask].long()
    prob = prob[mask].float()
    log_z = torch.logsumexp(scores, dim=-1)
    top = scores.gather(-1, idx)
    losses = (prob * (log_z[:, None] - top)).sum(dim=-1)
    if idx.shape[-1] < scores.shape[-1]:
        excluded = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, idx, True)
        tail_log_z = scores.masked_fill(excluded, -torch.inf).logsumexp(dim=-1)
        tail = (1 - prob.sum(dim=-1)).clamp_min(0)
        losses = losses + tail * (log_z - tail_log_z)
    return losses.mean()


def trace_tensors(row, device):
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
    mask = torch.tensor([row["loss_mask"]], dtype=torch.bool, device=device)
    if ids.shape != mask.shape or not 2 <= ids.shape[1] <= 262144 or not mask[:, 1:].any():
        raise ValueError(f"invalid trace length or answer mask: {row['id']}")
    return ids, mask


@torch.no_grad()
def teacher_cache(model, traces, path, device):
    from putare_ternary.sequence import decoder_hidden, head_logits

    for index, row in enumerate(traces):
        cache = path / f"{index:04d}.pt"
        row_id = signature(row)
        if cache.exists():
            if load_tensor(cache)["trace_sha256"] != row_id:
                raise ValueError(f"teacher cache trace mismatch: {cache}")
            continue
        ids, mask = trace_tensors(row, device)
        hidden = decoder_hidden(model, ids)
        top_ids, top_p = [], []
        for start in range(0, ids.shape[1] - 1, HEAD_CHUNK):
            part = hidden[:, start:min(start + HEAD_CHUNK, ids.shape[1] - 1)]
            logits = head_logits(model, part).float()
            if not torch.isfinite(logits).all():
                raise ValueError(f"non-finite teacher output: {row['id']}")
            logp, tokens = logits.log_softmax(-1).topk(64, dim=-1)
            top_ids.append(tokens.cpu().to(torch.int32))
            top_p.append(logp.exp().cpu())
        save_tensor(cache, {"trace_sha256": row_id, "input_ids": ids.cpu(),
                            "mask": mask[:, 1:].cpu(), "indices": torch.cat(top_ids, dim=1),
                            "probabilities": torch.cat(top_p, dim=1)})
        print(f"teacher-cache {index + 1}/{len(traces)}", flush=True)


def load_scales(params, values):
    if params.keys() != values.keys():
        raise ValueError("scale keys changed")
    with torch.no_grad():
        for name, parameter in params.items():
            value = values[name]
            if value.shape != parameter.shape or value.dtype != torch.float32 or not value.isfinite().all():
                raise ValueError(f"invalid saved scale: {name}")
            parameter.copy_(value)


def scale_snapshot(params):
    return {name: value.detach().cpu().clone() for name, value in params.items()}


def scale_identity(params):
    hashed = hashlib.sha256()
    for name, value in params.items():
        hashed.update(name.encode("utf-8") + b"\0")
        cpu = value.detach().cpu().contiguous()
        hashed.update(memoryview(cpu.numpy()).cast("B"))
    return hashed.hexdigest()


def dust_expert_identity(expert_backend, dust_schedule):
    if dust_schedule == DEPTH_DUST_SCHEDULE:
        return 'hip_g128_wmma_count32_v1'
    return 'hip_g128_bf16_v1' if expert_backend == 'hip' else 'reference'


def training_steps(model, quant, cache_dir, n_items, run_dir, device, assess=None, resume=True, execution=None,
                   expert_backend='reference', dust_schedule='per_site'):
    from dust_distill import dust_optimizer, dust_step

    if n_items < 1:
        raise ValueError("no usable teacher traces")
    if expert_backend not in ('reference', 'hip'):
        raise ValueError('unsupported Dust expert backend')
    execution = dict(execution or {})
    if dust_schedule not in ('per_site', DEPTH_DUST_SCHEDULE):
        raise ValueError('unsupported Dust schedule')
    grouped = dust_schedule == DEPTH_DUST_SCHEDULE
    if grouped and (expert_backend != 'hip'
                    or execution.get('credit_mode', 'same_token') != 'same_token'
                    or execution.get('physical_draw_batch_size', 2) != 2):
        raise ValueError('depth10_prefix requires packed HIP, same_token credit and draw batch 2')
    backend_identity = dust_expert_identity(expert_backend, dust_schedule)
    model.eval()
    optimizer, params = dust_optimizer(model, quant, DUST_RECIPE)
    checkpoint = run_dir / "dust-distill.pt"
    start, best_score, best_step = 0, None, None
    if resume and checkpoint.exists():
        saved = load_tensor(checkpoint)
        if (saved.get("method") != "dust" or saved.get("recipe") != DUST_RECIPE
                or saved.get("expert_backend", 'reference') != backend_identity
                or saved.get("dust_schedule", 'per_site') != dust_schedule
                or saved.get("execution", {}) != execution
                or saved.get("items") != n_items or not 0 < saved.get("done", 0) <= n_items):
            raise ValueError("Dust distillation checkpoint does not match data")
        load_scales(params, saved["scales"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best_score, best_step = saved["done"], saved["best_score"], saved["best_step"]
        if best_step is not None:
            best_path = run_dir / f"best-dust-scales-{best_step:03d}.pt"
            if not best_path.exists():
                raise ValueError("best Dust checkpoint missing")
            best_checkpoint = load_tensor(best_path)
            if (best_checkpoint.get('dust_schedule', 'per_site') != dust_schedule
                    or best_checkpoint.get('expert_backend', 'reference') != backend_identity):
                raise ValueError('best Dust checkpoint uses a different schedule or expert backend')
    if grouped and start < n_items:
        from dust_depth_grouped import depth_grouped_step, warm_depth_grouped_projection
        from expert_packed_hip import packed_grouped_experts
    elif expert_backend == 'hip' and start < n_items:
        from expert_packed_hip import packed_experts
    for index in range(start, n_items):
        step = index + 1
        started = time.monotonic()
        cache = load_tensor(cache_dir / f"{index:04d}.pt")
        with torch.no_grad():
            if grouped:
                if index == start:
                    before_warmup = time.monotonic()
                    warm_depth_grouped_projection(model, quant, cache['input_ids'].shape[-1])
                    save_json(run_dir / 'dust-projection-warmup.json',
                              {'from_step': step, 'elapsed_seconds': time.monotonic() - before_warmup})
                    started = time.monotonic()
                with packed_grouped_experts(model):
                    result = depth_grouped_step(model, quant, cache, optimizer, DUST_RECIPE,
                                                seed=SEED + index,
                                                progress=lambda item: print(f'Dust group {item}', flush=True))
            else:
                with (packed_experts(model) if expert_backend == 'hip' else nullcontext()):
                    result = dust_step(model, quant, cache, optimizer, DUST_RECIPE,
                                       seed=SEED + index, token_chunk_size=HEAD_CHUNK,
                                       progress=lambda item: print(
                                           f"Dust site {item['index']}/{item['total']} "
                                           f"{item['site']} draw {item['draw']}/{item['draws']}", flush=True), **execution)
        if any(not value.isfinite().all() for value in params.values()):
            raise ValueError("non-finite scales after update")
        elapsed = time.monotonic() - started
        save_json(run_dir / "dust-step-metrics" / f"{step:03d}.json", {**result, "elapsed_seconds": elapsed})
        print(f"Dust {step}/{n_items}, loss={result['loss']:.6f}, seconds={elapsed:.2f}", flush=True)
        if assess is not None and (step == 1 or step % 8 == 0 or step == n_items):
            model.eval()
            correct, fixed_loss = assess(step, scale_identity(params))
            candidate = (correct, -fixed_loss)
            if best_score is None or candidate > tuple(best_score):
                best_score, best_step = candidate, step
                save_tensor(run_dir / f"best-dust-scales-{step:03d}.pt",
                            {"method": "dust", "recipe": DUST_RECIPE,
                             "expert_backend": backend_identity, "execution": execution,
                             "dust_schedule": dust_schedule,
                             "scales": scale_snapshot(params), "step": step})
        save_tensor(checkpoint, {"method": "dust", "recipe": DUST_RECIPE, "execution": execution,
                                 "expert_backend": backend_identity, "dust_schedule": dust_schedule,
                                 "done": step, "items": n_items, "scales": scale_snapshot(params),
                                 "optimizer": optimizer.state_dict(), "best_score": best_score,
                                 "best_step": best_step})
    model.eval()
    if assess is None:
        return checkpoint
    best = run_dir / f"best-dust-scales-{best_step:03d}.pt"
    load_scales(params, load_tensor(best)["scales"])
    return best


@torch.no_grad()
def validation_loss(model, cache_path, device):
    from putare_ternary.sequence import decoder_hidden, head_logits

    cache = {key: value.to(device) for key, value in load_tensor(cache_path).items()
             if isinstance(value, torch.Tensor)}
    hidden = decoder_hidden(model, cache["input_ids"])
    mask = cache["mask"]
    count, result = int(mask.sum().item()), 0.0
    if count <= 0:
        raise ValueError("empty validation answer mask")
    for start in range(0, mask.shape[1], HEAD_CHUNK):
        part = slice(start, min(start + HEAD_CHUNK, mask.shape[1]))
        subset = int(mask[:, part].sum().item())
        if subset:
            loss = loss_terms(head_logits(model, hidden[:, part]), cache["indices"][:, part],
                              cache["probabilities"][:, part], mask[:, part])
            result += loss.item() * subset
    return result / count


@torch.no_grad()
def capture_routing(model, traces, device):
    from putare_ternary.sequence import decoder_hidden

    observed = {}

    def record(i):
        def hook(_module, _args, output):
            _, weights, choices = output
            observed.setdefault(str(i), []).append({
                "ids": choices.detach().cpu().to(torch.int16),
                "weights": weights.detach().cpu().float(),
            })
        return hook

    handles = [layer.router.register_forward_hook(record(i))
               for i, layer in enumerate(model.base.model.layers)]
    try:
        for row in traces:
            ids, _ = trace_tensors(row, device)
            decoder_hidden(model, ids)
    finally:
        for handle in handles:
            handle.remove()
    if len(observed) != len(handles) or any(len(rows) != len(traces) for rows in observed.values()):
        raise ValueError("incomplete router capture")
    return observed


def routing_summary(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("router inventory mismatch")
    report = {}
    for layer, original in reference.items():
        overlap, exact, tokens, delta = 0, 0, 0, 0.0
        for a, b in zip(original, candidate[layer], strict=True):
            ai, bi = a["ids"].reshape(-1, 8), b["ids"].reshape(-1, 8)
            aw, bw = a["weights"].reshape(-1, 8), b["weights"].reshape(-1, 8)
            if ai.shape != bi.shape:
                raise ValueError("router token count mismatch")
            common = ai[:, :, None] == bi[:, None, :]
            shared = common.sum((1, 2))
            delta += ((aw[:, :, None] - bw[:, None, :]).abs() * common).sum().item()
            overlap += shared.sum().item()
            exact += (shared == 8).sum().item()
            tokens += ai.shape[0]
        report[layer] = {"tokens": tokens, "top8_overlap": overlap / (8 * tokens),
                         "same_top8_set": exact / tokens,
                         "matched_weight_mae": delta / overlap if overlap else None}
    return report


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--local-rx9070xt", action="store_true",
                        help="RX 9070 XT에서 한 번의 파일럿만 실행")
    parser.add_argument("--resume-pre-dust", action="store_true",
                        help="완료된 GPTQ와 실패한 첫 Dust 추정을 확인하고 재개")
    parser.add_argument("--linear-backend", choices=("reference", "hip"),
                        help="로컬 RX 9070 XT는 HIP, 그 외는 reference가 기본값")
    parser.add_argument("--dust-schedule", choices=("auto", "per_site", DEPTH_DUST_SCHEDULE), default="auto",
                        help="로컬 HIP의 표준 Dust 설정에서는 10층 단위 교란과 앞부분 재사용을 적용")
    parser.add_argument("--reuse-teacher-pilot", type=Path)
    parser.add_argument("--heldout-records", type=Path)
    parser.add_argument("--dust-credit", choices=("same_token", "causal_suffix"), default="same_token")
    parser.add_argument("--dust-draw-batch", type=int, choices=(1, 2), default=2)
    parser.add_argument("--reference-fast", action="store_true",
                        help="실제 G4 교사 일치 확인을 마친 평가 가속 경로 사용")
    args = parser.parse_args()
    if args.linear_backend is None:
        args.linear_backend = 'hip' if args.local_rx9070xt else 'reference'
    supports_depth = (args.local_rx9070xt and args.linear_backend == 'hip'
                      and args.dust_credit == 'same_token' and args.dust_draw_batch == 2)
    if args.dust_schedule == 'auto':
        args.dust_schedule = DEPTH_DUST_SCHEDULE if supports_depth else 'per_site'
    elif args.dust_schedule == DEPTH_DUST_SCHEDULE and not supports_depth:
        parser.error('depth10_prefix requires local RX 9070 XT, packed HIP, same_token credit and draw batch 2')
    return args


@contextmanager
def reference_generation(model, enabled):
    if not enabled:
        yield
        return
    from reference_dispatch import reference_dispatch
    from reference_inference import reference_cache

    with torch.no_grad(), reference_dispatch(model), reference_cache(model):
        yield


def gpu_metrics(started, phase):
    return {"through_phase": phase, "elapsed_seconds": time.monotonic() - started,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


@contextmanager
def measured_phase(root, name):
    """종료와 실패 양쪽 모두 단계의 경과 시간과 GPU 피크를 보존한다."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    status = "failed"
    print(f"phase {name} 시작", flush=True)
    try:
        yield
        status = "complete"
    finally:
        metrics = gpu_metrics(started, name)
        metrics["status"] = status
        save_json(root / "phase-metrics" / f"{name}.json", metrics)
        print(f"phase {name}: {metrics}", flush=True)


def expert_identity(model):
    """기존 expert 코드와 스케일 모두의 불변성을 검증한다."""
    hashed = hashlib.sha256()
    count = 0
    for name, value in model.state_dict().items():
        if ".experts." not in f".{name}":
            continue
        cpu = value.detach().cpu().contiguous()
        hashed.update(name.encode("utf-8") + b"\0")
        hashed.update(str(cpu.dtype).encode("ascii") + b"\0")
        hashed.update(str(tuple(cpu.shape)).encode("ascii") + b"\0")
        hashed.update(memoryview(cpu.view(torch.uint8).numpy()).cast("B"))
        count += 1
    if not count:
        raise ValueError("teacher routed expert inventory is empty")
    return {"sha256": hashed.hexdigest(), "tensors": count}


def quality_reports(data_eval, model, tokenizer, groups, output, identity, code_grader):
    verdict = {}
    for name, cases in groups.items():
        verdict[name] = data_eval.score(model, tokenizer, cases, output / f"{name}.jsonl", identity, code_grader=code_grader)
        counts = verdict[name]["counts"]
        print(f"quality {name}: {counts}", flush=True)
    save_json(output / "report.json", verdict)
    return verdict


def paired_gate(data_eval, baseline, candidate, preserve_all_dev=True):
    results = {}
    for name, base in baseline.items():
        report = candidate[name]
        if not base["complete"] or not report["complete"]:
            results[name] = {"passed": False, "status": "incomplete"}
            continue
        verdict = data_eval.quality_gate(base, report, max_drop=0)
        if name == "dev" and preserve_all_dev:
            expected = {row["id"] for row in base["rows"] if row["status"] == "pass"}
            got = {row["id"] for row in report["rows"] if row["status"] == "pass"}
            verdict["lost_cases"] = sorted(expected - got)
            verdict["passed"] = verdict["passed"] and not verdict["lost_cases"]
        results[name] = verdict
    return {"passed": all(x["passed"] for x in results.values()), "groups": results}


def norm_available(model, quant, norm_path):
    if not hasattr(quant, "quantize_final_norm"):
        raise RuntimeError("final norm quantization is unavailable")
    norm = quant.quantize_final_norm(model)
    save_tensor(norm_path, {"state": norm.state_dict(), "eps": norm.eps, "width": norm.width})


def package_candidate(model, quant, selected, root, identity):
    """G4 기준 모델을 정밀도 손실 없이 로컬 GGUF 변환 단계에 넘긴다."""
    from safetensors.torch import save_file

    output = root / f"{selected}-fp32-scales.safetensors"
    state = {}
    inventory = {}
    for name, module in quant.quantized_inventory(model):
        state[f"{name}.codes"] = module.packed_codes.detach().cpu().contiguous()
        scale = module.s0.detach().float() * module.log_mult.detach().float().exp()
        if not torch.isfinite(scale).all():
            raise ValueError(f"non-finite export scale: {name}")
        state[f"{name}.scales"] = scale.cpu().contiguous()
        entry = {"width": int(module.width), "group": 64,
                 "scale_dtype": "float32", "code_packing": "openbonsai_2bit_v1"}
        if isinstance(module, quant.PackedTernary):
            state[f"{name}.signs"] = module.signs.detach().cpu().contiguous()
            entry.update({"rows": int(module.rows), "rotation": "signed_hadamard64"})
            if name == "base.model.embed_tokens.packed":
                entry["embedding_scale"] = float(model.base.model.embed_tokens.scale)
        else:
            entry.update({"rows": 1, "rotation": "none", "eps": module.eps})
        inventory[name] = entry
    if not inventory:
        raise ValueError("cannot export empty candidate")
    tmp = output.with_suffix(".safetensors.partial")
    save_file(state, str(tmp), metadata={"identity": identity, "variant": selected})
    tmp.replace(output)
    save_json(root / f"{selected}-manifest.json", {"variant": selected, "identity": identity,
              "digest": digest(output), "tensors": inventory})


def main():
    import data_eval
    import preflight
    import quant
    from transformers import AutoTokenizer

    args = arguments()
    if args.local_rx9070xt:
        if args.mode != "pilot":
            raise ValueError("RX 9070 XT 실행은 pilot 한 스텝으로 제한됩니다")
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError("AMD ROCm PyTorch가 감지되지 않았습니다")
        if "9070 XT" not in torch.cuda.get_device_name(0).upper():
            raise RuntimeError("RX 9070 XT가 감지되지 않았습니다")
    else:
        preflight.check_gpu()
    if args.linear_backend == "hip" and not torch.version.hip:
        raise ValueError("HIP 직접 연산은 ROCm에서만 실행됩니다")
    if args.reuse_teacher_pilot is not None and (args.mode != "pilot" or args.resume_pre_dust):
        raise ValueError("이전 교사 응답은 새 파일럿의 GPTQ용으로만 사용할 수 있습니다")
    execution = {**DUST_EXECUTION, "credit_mode": args.dust_credit, "physical_draw_batch_size": args.dust_draw_batch}
    teacher_hashes = json.loads((ASSETS / "teacher-sha256.json").read_text(encoding="utf-8"))
    # 노트북과 CLI 양쪽에서 동일한 모델을 요구한다.
    preflight.verify_teacher(args.teacher_dir, teacher_hashes)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    root = args.run_dir / args.mode
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "mode": args.mode, "teacher": teacher_hashes, "group_size": 64,
        "sources": {name: digest(Path(__file__).with_name(name))
                    for name in ("run.py", "quant.py", "gptq_format.py", "data_eval.py", "preflight.py", "dust_distill.py")},
        "config": digest(ASSETS / "config.json"), "dev_cases": digest(ASSETS / "dev.json"),
        "method": "dust", "dust_recipe": DUST_RECIPE, "seed": SEED,
        "local_rx9070xt": args.local_rx9070xt,
        "teacher_max_new_tokens": 2048 if args.mode == "pilot" else 262144,
        "gptq_format": quant.GPTQ_FORMAT, "linear_backend": args.linear_backend,
        "dust_execution": execution, "sampling": GOOGLE_SAMPLING,
        "expert_dust_backend": dust_expert_identity(args.linear_backend, args.dust_schedule),
    }
    if args.reuse_teacher_pilot is not None:
        identity["teacher_trace_source"] = digest(args.reuse_teacher_pilot / "calibration.jsonl")
    if args.linear_backend == "hip":
        identity["sources"].update({
            name: digest(Path(__file__).with_name(name)) for name in ("packed_hip.py", "packed_hip.hip", "expert_packed_hip.py")
        })
    if args.mode == "full":
        if args.heldout_records is None or digest(args.heldout_records) != HELDOUT_SHA256:
            raise ValueError("전체 실험에는 고정 AIME30·LiveCodeBench175 스냅샷이 필요합니다")
        identity["heldout_records_sha256"] = HELDOUT_SHA256
        identity["grader"] = digest(Path(__file__).with_name("grader.py"))
        identity["wasm"] = digest(ASSETS / "python.wasm")
    if args.reference_fast:
        for name in ("reference_dispatch.py", "reference_inference.py"):
            identity["sources"][name] = digest(Path(__file__).with_name(name))
    if args.dust_schedule == DEPTH_DUST_SCHEDULE:
        identity['dust_schedule'] = args.dust_schedule
        for name in ('dust_depth_grouped.py', 'reference_dispatch.py'):
            identity['sources'][name] = digest(Path(__file__).with_name(name))
    if args.resume_pre_dust and (args.mode != "pilot" or not args.local_rx9070xt):
        raise ValueError("pre-Dust resume is supported only for the RX 9070 XT pilot")
    if not args.resume_pre_dust:
        assert_same_run(root / "run-identity.json", identity)
    run_key = signature(identity)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_dir, local_files_only=True)
    pilot = args.mode == "pilot"
    if pilot:
        case = {"id": "pilot:math:001", "kind": "math", "dataset": "pilot",
                "prompt": "What is 19 plus 23? Show your calculation and provide the final answer.",
                "reference": "42"}
        groups = {"calibration": [case], "distill": [case], "dev": [], "final": [], "long": []}
        data = {"pilot_case": case}
    else:
        groups, data = data_eval.build_data(tokenizer, ASSETS / "config.json", ASSETS / "dev.json",
                                           root / "data", include_legacy_final=False)
        with args.heldout_records.open(encoding="utf-8") as heldout:
            data_eval.validate_heldout_disjoint(groups, (json.loads(line) for line in heldout if line.strip()))
    if args.resume_pre_dust:
        run_key, resume_rows = validate_pre_dust_resume(root, identity, case, data_eval)
    else:
        assert_same_run(root / "data-identity.json", data)
    with measured_phase(root, "teacher_reload" if args.resume_pre_dust else "teacher_load"):
        model = quant.load_teacher(args.teacher_dir, device)
    expert_before = expert_identity(model)
    if args.resume_pre_dust:
        if json.loads((root / "expert-before.json").read_text(encoding="utf-8")) != expert_before:
            raise ValueError("pre-Dust teacher expert checksum mismatch")
    else:
        save_json(root / "expert-before.json", expert_before)
    code_grader = None
    if not pilot:
        from grader import WasiGrader
        code_grader = WasiGrader(ASSETS / "python.wasm")

    suite = {"dev": groups["dev"]}
    baseline = None
    with measured_phase(root, "teacher_resume" if args.resume_pre_dust else "teacher_generation"), reference_generation(model, args.reference_fast):
        if args.resume_pre_dust:
            calibration_all = resume_rows
            train_all = resume_rows
        elif args.reuse_teacher_pilot is not None:
            row = reuse_verified_pilot_trace(args.reuse_teacher_pilot, teacher_hashes, case, data_eval)
            prompt_ids = data_eval.encode_prompt(tokenizer, case["prompt"])
            if row["input_ids"][:len(prompt_ids)] != prompt_ids or row["loss_mask"].count(0) != len(prompt_ids):
                raise ValueError("reused Thinking prompt tokens differ")
            calibration_all = train_all = [row]
            trace_file = root / "calibration.jsonl"
            encoded = json.dumps(row, ensure_ascii=False) + "\n"
            if trace_file.exists() and json.loads(trace_file.read_text(encoding="utf-8")) != row:
                raise ValueError("existing pilot trace differs")
            if not trace_file.exists():
                tmp = trace_file.with_suffix(".jsonl.partial")
                tmp.write_text(encoded, encoding="utf-8")
                tmp.replace(trace_file)
        else:
            calibration_all = data_eval.generate_teacher(
                model, tokenizer, groups["calibration"],
                root / "calibration.jsonl", run_key, code_grader=code_grader,
                max_new_tokens=identity["teacher_max_new_tokens"],
            )
            train_all = calibration_all if pilot else data_eval.generate_teacher(
                model, tokenizer, groups["distill"], root / "distillation.jsonl", run_key,
                code_grader=code_grader,
            )
        calibration = [row for row in calibration_all if row.get("usable") is True]
        train = [row for row in train_all if row.get("usable") is True]
        if not calibration or not train:
            raise RuntimeError("검증된 정상 종료 교사 응답이 없습니다")
        print(f"usable teacher traces: calibration={len(calibration)}/{len(calibration_all)} "
              f"distill={len(train)}/{len(train_all)}", flush=True)
        assert_same_run(root / "trace-digests.json", {"calibration": signature(calibration), "train": signature(train)})

    with measured_phase(root, "teacher_cache_resume" if args.resume_pre_dust else "teacher_cache"), reference_generation(model, args.reference_fast):
        teacher_cache(model, train, root / "teacher-cache", device)
        if not pilot:
            teacher_cache(model, calibration[:1], root / "validation-cache", device)
            router_path = root / "teacher-router.pt"
            if not router_path.exists():
                save_tensor(router_path, capture_routing(model, calibration[:4], device))
            baseline = quality_reports(data_eval, model, tokenizer, suite, root / "teacher-eval", run_key, code_grader)
            if not all(x["complete"] for x in baseline.values()):
                raise RuntimeError("teacher grading incomplete; see teacher-eval/report.json")

    def batches():
        print(f"GPTQ activation collection: {len(calibration)} traces", flush=True)
        for row in calibration:
            ids, _ = trace_tensors(row, "cpu")
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    with measured_phase(root, "gptq_restore" if args.resume_pre_dust else "gptq"), reference_generation(model, args.reference_fast):
        if args.resume_pre_dust:
            quant.load_quantized(model, root / "gptq", allow_legacy=True, linear_backend=args.linear_backend)
        else:
            quant.calibrate(model, batches, root / "gptq", layer_limit=None,
                            identity=signature({"run": run_key, "calibration": calibration}),
                            linear_backend=args.linear_backend)
    expert_after_gptq = expert_identity(model)
    if expert_after_gptq != expert_before:
        raise ValueError("GPTQ 변경 중 expert 코드 또는 스케일이 바뀌었습니다")

    def assess(step, scale_hash):
        with reference_generation(model, args.reference_fast):
            report = data_eval.score(model, tokenizer, groups["dev"],
                                     root / "dev-progress" / f"{step:03d}-{scale_hash}.jsonl",
                                     f"{run_key}:{step}:{scale_hash}", code_grader=code_grader)
        if not report["complete"]:
            raise RuntimeError(f"development grading incomplete at update {step}")
        return report["counts"]["pass"], validation_loss(model, root / "validation-cache" / "0000.pt", device)

    with measured_phase(root, "dust"):
        selected_scales = training_steps(model, quant, root / "teacher-cache", len(train), root, device,
                                         assess=None if pilot else assess, execution=execution,
                                         expert_backend=args.linear_backend, dust_schedule=args.dust_schedule)
    expert_after_dust = expert_identity(model)
    save_json(root / "expert-after.json", expert_after_dust)
    if expert_after_dust != expert_before:
        raise ValueError("Dust 변경 중 expert 코드 또는 스케일이 바뀌었습니다")
    metrics = gpu_metrics(started, "distillation")
    phases = [json.loads(path.read_text(encoding="utf-8"))
              for path in (root / "phase-metrics").glob("*.json")]
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        metrics[key] = max(item[key] for item in phases)
    save_json(root / "gpu-metrics.json", metrics)
    if pilot:
        print(f"Dust pilot complete: {metrics}", flush=True)
        return

    best_id = digest(selected_scales)
    save_json(root / "routing.json", routing_summary(load_tensor(root / "teacher-router.pt"),
                                                      capture_routing(model, calibration[:4], device)))
    with reference_generation(model, args.reference_fast):
        packed = quality_reports(data_eval, model, tokenizer, suite, root / "candidate-eval", best_id, code_grader)
    primary = paired_gate(data_eval, baseline, packed)
    save_json(root / "quality-gate.json", primary)
    if not primary["passed"]:
        save_json(root / "gpu-metrics.json", gpu_metrics(started, "candidate_eval"))
        print(f"quality gate failed: {primary}", flush=True)
        return
    package_candidate(model, quant, "main", root, best_id)
    save_json(root / "selection.json", {"selected": None, "candidate": "main",
              "status": "pending_aime30_lcb175", "dev": primary, "best_scales_sha256": best_id})
    save_json(root / "gpu-metrics.json", gpu_metrics(started, "dev_selection"))
    print("Dust candidate ready for official AIME/LiveCodeBench evaluation", flush=True)


if __name__ == "__main__":
    main()
