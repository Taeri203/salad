"""SALAD score 기반 질문 라우팅 — 200개 대규모 검증.

FACTUAL  100: TriviaQA validation (처음 100개)
CREATIVE 100: data/creative_100.json

Usage:
    python scripts/routing_test_200.py                          # Qwen3-4B fp16
    python scripts/routing_test_200.py --model Qwen/Qwen3-32B  # 32B 4bit quantized
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import random
import re
import time
import statistics

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from salad_kit import SALADInjector, HallucinationDetector

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
parser.add_argument("--n", type=int, default=100)
parser.add_argument("--quant", choices=["none", "4bit", "8bit"], default=None,
                    help="Quantization mode. Auto-detected if omitted (4bit for >=14B models)")
args = parser.parse_args()

MODEL = args.model
N = args.n

param_hint = sum(int(s) for s in MODEL.split("-")[-1].replace("B", "").split(".") if s.isdigit())
if args.quant is None:
    USE_QUANT = "4bit" if param_hint >= 14 or "32B" in MODEL or "70B" in MODEL else "none"
else:
    USE_QUANT = args.quant

# ── 데이터 준비 ──
print("데이터 준비...", flush=True)

print("  TriviaQA 로딩...", flush=True)
tqa = load_dataset("trivia_qa", "unfiltered", split="validation")
factual_qs = [tqa[i]["question"] for i in range(min(N, len(tqa)))]
print(f"  FACTUAL: {len(factual_qs)}개", flush=True)

with open("data/creative_100.json", encoding="utf-8") as f:
    raw = json.load(f)[:N]
    creative_qs = [item["question"] if isinstance(item, dict) else item for item in raw]
print(f"  CREATIVE: {len(creative_qs)}개\n", flush=True)

# ── 모델 ──
quant_label = f"4bit-bnb" if USE_QUANT == "4bit" else f"8bit-bnb" if USE_QUANT == "8bit" else "fp16"
print(f"모델: {MODEL} ({quant_label})", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

load_kwargs: dict = {"trust_remote_code": True}

if USE_QUANT == "4bit":
    load_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    load_kwargs["device_map"] = "auto"
elif USE_QUANT == "8bit":
    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    load_kwargs["device_map"] = "auto"
else:
    load_kwargs["dtype"] = torch.float16

model = AutoModelForCausalLM.from_pretrained(MODEL, **load_kwargs)

salad_device = "cuda" if USE_QUANT == "none" else None
model = SALADInjector.inject(
    model, max_iter=1, recursive=False, precision="fp16", device=salad_device,
)
detector = HallucinationDetector(model, tokenizer, threshold=0.40)
elapsed_load = time.perf_counter() - t0
print(f"  로드: {elapsed_load:.1f}s", flush=True)
if torch.cuda.is_available():
    print(f"  VRAM (after load): {torch.cuda.max_memory_allocated()/1024**2:.0f} MB\n", flush=True)


def run_batch(label: str, questions: list[str]) -> list[float]:
    print(f"{'=' * 60}", flush=True)
    print(f"  {label} ({len(questions)}개)", flush=True)
    print(f"{'=' * 60}", flush=True)
    scores: list[float] = []
    t0 = time.perf_counter()
    for i, q in enumerate(questions):
        r = detector.generate(q, max_new_tokens=80)
        scores.append(r.mean_score)
        if (i + 1) % 20 == 0:
            avg = sum(scores) / len(scores)
            elapsed = time.perf_counter() - t0
            print(
                f"  [{i+1:3d}/{len(questions)}] "
                f"avg={avg:.4f}  last={r.mean_score:.4f}  "
                f"({elapsed:.0f}s)",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    avg = sum(scores) / len(scores)
    print(f"  완료: avg={avg:.4f}  ({elapsed:.0f}s)\n", flush=True)
    return scores


t_total = time.perf_counter()
f_scores = run_batch("FACTUAL (TriviaQA)", factual_qs)
c_scores = run_batch("CREATIVE (철학/윤리/추론)", creative_qs)
total_time = time.perf_counter() - t_total

# ── 통계 ──
f_mean = statistics.mean(f_scores)
c_mean = statistics.mean(c_scores)
f_std = statistics.stdev(f_scores)
c_std = statistics.stdev(c_scores)
f_med = statistics.median(f_scores)
c_med = statistics.median(c_scores)

gap = f_mean - c_mean
effect = gap / ((f_std + c_std) / 2) if (f_std + c_std) > 0 else 0

print(f"{'=' * 60}", flush=True)
print("  통계 요약", flush=True)
print(f"{'=' * 60}\n", flush=True)
print(f"  {'':12s} | {'mean':>8s} | {'std':>8s} | {'median':>8s}", flush=True)
print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}", flush=True)
print(f"  {'FACTUAL':<12s} | {f_mean:>8.4f} | {f_std:>8.4f} | {f_med:>8.4f}", flush=True)
print(f"  {'CREATIVE':<12s} | {c_mean:>8.4f} | {c_std:>8.4f} | {c_med:>8.4f}", flush=True)
print(f"\n  차이 (F−C): {gap:+.4f}", flush=True)
print(f"  Cohen's d : {effect:.3f}", flush=True)

if gap > 0.001:
    print("  → FACTUAL > CREATIVE ✅", flush=True)
else:
    print("  → 가설 불일치", flush=True)

# ── Threshold sweep ──
print(f"\n  {'─' * 56}", flush=True)
print("  Threshold별 라우팅 정확도 (FACTUAL=양성)", flush=True)
print(f"  {'─' * 56}\n", flush=True)
print(f"  {'Thr':>7s} | {'Acc':>5s} | {'F↑':>5s} | {'C↓':>5s} | {'Prec':>5s} | {'Rec':>5s} | {'F1':>5s}", flush=True)
print(f"  {'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}", flush=True)

best_acc, best_f1, best_t_acc, best_t_f1 = 0.0, 0.0, 0.0, 0.0

lo = int((min(f_scores + c_scores) - 0.005) * 10000)
hi = int((max(f_scores + c_scores) + 0.005) * 10000)
step = max(1, (hi - lo) // 40)

for t1 in range(lo, hi, step):
    thr = t1 / 10000.0
    f_pos = sum(1 for s in f_scores if s >= thr)
    c_neg = sum(1 for s in c_scores if s < thr)
    acc = (f_pos + c_neg) / (len(f_scores) + len(c_scores))
    tp, fp = f_pos, len(c_scores) - c_neg
    fn = len(f_scores) - f_pos
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    if acc > best_acc:
        best_acc, best_t_acc = acc, thr
    if f1 > best_f1:
        best_f1, best_t_f1 = f1, thr
    print(
        f"  {thr:>7.4f} | {acc:>4.0%} | {f_pos:>3d} | {c_neg:>3d} | "
        f"{prec:>4.0%} | {rec:>4.0%} | {f1:>4.0%}",
        flush=True,
    )

print(f"\n  ★ 최적 Accuracy: thr={best_t_acc:.4f}  acc={best_acc:.0%}", flush=True)
print(f"  ★ 최적 F1:       thr={best_t_f1:.4f}  F1={best_f1:.0%}", flush=True)

# ── 분포 히스토그램 (텍스트) ──
print(f"\n  {'─' * 56}", flush=True)
print("  Score 분포 (텍스트 히스토그램)", flush=True)
print(f"  {'─' * 56}\n", flush=True)

bins = 20
all_s = f_scores + c_scores
lo_b = min(all_s)
hi_b = max(all_s)
bw = (hi_b - lo_b) / bins

for b in range(bins):
    edge = lo_b + b * bw
    f_cnt = sum(1 for s in f_scores if edge <= s < edge + bw)
    c_cnt = sum(1 for s in c_scores if edge <= s < edge + bw)
    f_bar = "█" * f_cnt
    c_bar = "░" * c_cnt
    print(f"  {edge:.4f} | {f_bar}{c_bar}  F={f_cnt} C={c_cnt}", flush=True)

print(f"\n  █ = FACTUAL, ░ = CREATIVE", flush=True)

# ── Keyword Baseline 함수 ──
FACTUAL_PATTERNS = re.compile(
    r"\b(who|what|when|where|which|how many|how much|"
    r"in what year|what year)\b",
    re.IGNORECASE,
)


def keyword_classify(question: str) -> str:
    return "FACTUAL" if FACTUAL_PATTERNS.search(question) else "CREATIVE"


# ── 5-Fold Cross Validation (SALAD + Keyword 동시 평가) ──
# score + label + 원문 질문을 하나로 묶는다
all_questions = factual_qs + creative_qs
all_labels = [1] * len(factual_qs) + [0] * len(creative_qs)
all_scores_flat = f_scores + c_scores
all_items: list[tuple[float, int, str]] = list(
    zip(all_scores_flat, all_labels, all_questions)
)

random.seed(42)
random.shuffle(all_items)

K = 5
fold_size = len(all_items) // K


def _find_best_thr(items: list[tuple[float, int, str]]) -> float:
    fs = [s for s, lbl, _ in items if lbl == 1]
    cs = [s for s, lbl, _ in items if lbl == 0]
    all_s = [s for s, _, _ in items]
    lo_t = int((min(all_s) - 0.005) * 10000)
    hi_t = int((max(all_s) + 0.005) * 10000)
    step_t = max(1, (hi_t - lo_t) // 80)
    best_thr, best_a = 0.0, 0.0
    for t1 in range(lo_t, hi_t, step_t):
        thr = t1 / 10000.0
        a = (sum(1 for s in fs if s >= thr) + sum(1 for s in cs if s < thr)) / len(items)
        if a > best_a:
            best_a, best_thr = a, thr
    return best_thr


def _eval_salad(items: list[tuple[float, int, str]], thr: float) -> float:
    correct = sum(
        1 for s, lbl, _ in items
        if (lbl == 1 and s >= thr) or (lbl == 0 and s < thr)
    )
    return correct / len(items)


def _eval_keyword(items: list[tuple[float, int, str]]) -> float:
    correct = sum(
        1 for _, lbl, q in items
        if (lbl == 1 and keyword_classify(q) == "FACTUAL")
        or (lbl == 0 and keyword_classify(q) == "CREATIVE")
    )
    return correct / len(items)


print(f"\n  {'─' * 56}", flush=True)
print("  5-Fold Cross Validation 결과", flush=True)
print(f"  {'─' * 56}", flush=True)

salad_accs: list[float] = []
kw_accs: list[float] = []

for fold in range(K):
    test_start = fold * fold_size
    test_end = test_start + fold_size
    test_set = all_items[test_start:test_end]
    train_set = all_items[:test_start] + all_items[test_end:]

    thr = _find_best_thr(train_set)
    s_acc = _eval_salad(test_set, thr)
    k_acc = _eval_keyword(test_set)

    salad_accs.append(s_acc)
    kw_accs.append(k_acc)
    print(f"  Fold {fold+1}: SALAD={s_acc:.0%}  Keyword={k_acc:.0%}", flush=True)

s_mean = statistics.mean(salad_accs)
s_std = statistics.stdev(salad_accs) if len(salad_accs) > 1 else 0
k_mean = statistics.mean(kw_accs)
k_std = statistics.stdev(kw_accs) if len(kw_accs) > 1 else 0

print(f"  {'─' * 56}", flush=True)
print(f"  SALAD   avg={s_mean:.0%}  std=±{s_std:.1%}", flush=True)
print(f"  Keyword avg={k_mean:.0%}  std=±{k_std:.1%}", flush=True)
print(f"  {'─' * 56}", flush=True)

# ── Keyword Baseline 전체 (참고용) ──
kw_f_hit = sum(1 for q in factual_qs if keyword_classify(q) == "FACTUAL")
kw_c_hit = sum(1 for q in creative_qs if keyword_classify(q) == "CREATIVE")
kw_full_acc = (kw_f_hit + kw_c_hit) / (len(factual_qs) + len(creative_qs))

print(f"\n  Keyword 상세 (전체 200개):", flush=True)
print(f"    FACTUAL  정분류: {kw_f_hit}/{len(factual_qs)} ({kw_f_hit/len(factual_qs):.0%})", flush=True)
print(f"    CREATIVE 정분류: {kw_c_hit}/{len(creative_qs)} ({kw_c_hit/len(creative_qs):.0%})", flush=True)

# ── 최종 비교 ──
print(f"\n  {'─' * 56}", flush=True)
print("  Method 비교", flush=True)
print(f"  {'─' * 56}\n", flush=True)
print(f"  {'Method':<30s} | {'Accuracy':>12s}", flush=True)
print(f"  {'-'*30}-+-{'-'*12}", flush=True)
print(f"  {'SALAD (optimal, full data)':<30s} | {best_acc:>11.0%}", flush=True)
print(f"  {'SALAD (5-fold CV)':<30s} | {s_mean:>5.0%} ± {s_std:.1%}", flush=True)
print(f"  {'Keyword (5-fold CV)':<30s} | {k_mean:>5.0%} ± {k_std:.1%}", flush=True)
print(f"  {'Keyword (full data)':<30s} | {kw_full_acc:>11.0%}", flush=True)

print(f"\n  총 소요시간: {total_time:.0f}s", flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  Peak VRAM: {peak:.0f} MB", flush=True)
