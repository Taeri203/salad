"""Residual damping iter 비교: vanilla / iter=1 / iter=3 / iter=5."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from salad_kit import SALADInjector

MODEL = "Qwen/Qwen3-0.6B"
QUESTIONS = [
    "지구는 왜 둥근가요?",
    "파이썬에서 리스트를 역순으로 정렬하려면?",
    "사랑이란 무엇인가요?",
]

GEN_KW = dict(
    max_new_tokens=150,
    do_sample=True,
    temperature=0.6,
    top_k=20,
    top_p=0.95,
    repetition_penalty=1.5,
)

print(f"모델: {MODEL} (fp16)  |  damping alpha=0.5", flush=True)
print("로딩 중...", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print(f"토크나이저 로드 ({time.perf_counter()-t0:.1f}s)\n", flush=True)


def make_input(q: str, device: str):
    msgs = [{"role": "user", "content": q}]
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return tokenizer(text, return_tensors="pt").to(device)


def bench(label: str, model):
    dev = str(next(model.parameters()).device)
    print(f"\n{'=' * 60}", flush=True)
    print(f"  {label}", flush=True)
    print(f"{'=' * 60}", flush=True)
    all_times, all_toks = [], []
    for q in QUESTIONS:
        inp = make_input(q, dev)
        in_len = inp["input_ids"].shape[1]
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, **GEN_KW)
        elapsed = time.perf_counter() - t
        n_tok = out.shape[1] - in_len
        answer = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
        tps = n_tok / elapsed if elapsed > 0 else 0
        score = getattr(model, "_salad_last_convergence_score", None)
        mean_it = getattr(model, "_salad_last_mean_iter", None)
        meta = ""
        if score is not None:
            meta = f" | score={score:.4f} iter={mean_it:.1f}"
        print(f"\nQ: {q}", flush=True)
        print(f"  {n_tok}tok | {elapsed:.1f}s | {tps:.1f}tok/s{meta}", flush=True)
        print(f"  {answer[:300]}", flush=True)
        all_times.append(elapsed)
        all_toks.append(n_tok)
    avg_tps = sum(all_toks) / sum(all_times) if sum(all_times) > 0 else 0
    print(f"\n  평균: {avg_tps:.1f} tok/s", flush=True)
    return avg_tps


results = {}

# 1) Vanilla
print("▶ Vanilla 로드...", flush=True)
m = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
).to("cuda")
results["Vanilla"] = bench("1) Vanilla (SALAD 없음)", m)
del m; torch.cuda.empty_cache()

# 2) SALAD iter=1 (모니터링)
print("\n▶ SALAD iter=1 로드...", flush=True)
m = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
m = SALADInjector.inject(
    m, max_iter=1, convergence_threshold=0.10,
    recursive=False, precision="fp16", device="cuda",
)
results["iter=1"] = bench("2) SALAD iter=1 (모니터링만)", m)
del m; torch.cuda.empty_cache()

# 3) SALAD iter=3, damping=0.5
print("\n▶ SALAD iter=3 로드...", flush=True)
m = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
m = SALADInjector.inject(
    m, max_iter=3, convergence_threshold=0.10, damping=0.5,
    recursive=False, precision="fp16", device="cuda",
)
results["iter=3"] = bench("3) SALAD iter=3, alpha=0.5", m)
del m; torch.cuda.empty_cache()

# 4) SALAD iter=5, damping=0.5
print("\n▶ SALAD iter=5 로드...", flush=True)
m = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
m = SALADInjector.inject(
    m, max_iter=5, convergence_threshold=0.10, damping=0.5,
    recursive=False, precision="fp16", device="cuda",
)
results["iter=5"] = bench("4) SALAD iter=5, alpha=0.5", m)
del m; torch.cuda.empty_cache()

# 요약
print(f"\n{'=' * 60}", flush=True)
print("  요약 (alpha=0.5 residual damping)", flush=True)
print(f"{'=' * 60}", flush=True)
for k, v in results.items():
    overhead = (1 - v / results["Vanilla"]) * 100 if results["Vanilla"] else 0
    print(f"  {k:12s}: {v:5.1f} tok/s  ({overhead:+.1f}%)", flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"\n  Peak VRAM: {peak:.0f} MB", flush=True)
