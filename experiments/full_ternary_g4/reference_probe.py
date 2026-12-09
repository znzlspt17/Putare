"""실제 G4에서 교사와 파일럿 후보의 가속 경로를 원래 경로와 대조한다."""
import argparse
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from data_eval import encode_prompt
from preflight import check_gpu, verify_teacher
from quant import load_quantized, load_teacher
from run import ASSETS, gpu_metrics, reference_generation, save_json


def evaluate(model, inputs, fast):
    rows = []
    with torch.inference_mode(), reference_generation(model, fast):
        # 초기 커널 준비와 가중치 캐시 채우기 비용을 따로 측정한다.
        for ids in inputs:
            torch.cuda.synchronize()
            t0 = time.monotonic()
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.cpu()
            torch.cuda.synchronize()
            prefill = time.monotonic() - t0
            started = time.monotonic()
            seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 do_sample=False, max_new_tokens=8)[0, ids.shape[1]:].tolist()
            torch.cuda.synchronize()
            rows.append((logits, seq, prefill, time.monotonic() - started))
    return rows


def compare(label, model, prompts, tokenizer):
    inputs = [torch.tensor([encode_prompt(tokenizer, prompt)], device="cuda") for prompt in prompts]
    original = evaluate(model, inputs, False)
    faster = evaluate(model, inputs, True)
    rows = []
    for ids, (lo, so, po, to), (lf, sf, pf, tf) in zip(inputs, original, faster, strict=True):
        rows.append({"prompt_tokens": ids.shape[1], "generated_tokens": len(so),
                     "logits_exact": torch.equal(lo, lf), "greedy_exact": so == sf,
                     "max_logit_delta": (lo.float() - lf.float()).abs().max().item(),
                     "original_prefill_s": po, "fast_prefill_s": pf,
                     "original_decode_s": to, "fast_decode_s": tf})
    print(f"reference probe {label}: {rows}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-dir", type=Path, required=True)
    parser.add_argument("--completed-pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_gpu()
    verify_teacher(args.teacher_dir, json.loads((ASSETS / "teacher-sha256.json").read_text(encoding="utf-8")))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_dir, local_files_only=True)
    model = load_teacher(args.teacher_dir, "cuda")
    data_dir = args.completed_pilot / "data"
    final = json.loads((data_dir / "final.json").read_text(encoding="utf-8"))
    long_cases = json.loads((data_dir / "long.json").read_text(encoding="utf-8"))
    prompts = [next(row["prompt"] for row in final if row["kind"] == kind) for kind in ("math", "code")]
    prompts.append(long_cases[0]["prompt"])
    teacher = compare("teacher", model, prompts, tokenizer)
    load_quantized(model, args.completed_pilot / "gptq").eval()
    pilot = compare("pilot", model, prompts, tokenizer)
    exact = all(r["logits_exact"] and r["greedy_exact"] for r in teacher + pilot)
    save_json(args.output, {"exact": exact, "teacher": teacher, "pilot": pilot,
                            "gpu": gpu_metrics(started, "reference_probe")})
    if not exact:
        raise SystemExit("reference probe mismatch")


if __name__ == "__main__":
    main()
