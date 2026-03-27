"""레이어별 SALAD convergence score 분석.

FACTUAL 20개 + CREATIVE 20개로 레이어별 수렴 패턴을 분석하고
터미널 히스토그램으로 시각화한다.

Usage:
    python scripts/layer_analysis.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import time
import statistics

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector

N = 20
MODEL = "Qwen/Qwen3-4B"

print("모델 로딩...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
)
SALADInjector.inject(model, device="cuda")
detector = HallucinationDetector(model, tokenizer)
print(f"  로드 완료. VRAM: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB\n", flush=True)

# ── 데이터 ──
print("데이터 준비...", flush=True)
ds = load_dataset("trivia_qa", "rc", split="validation", trust_remote_code=True)
factual_qs = [ds[i]["question"] for i in range(N)]

with open("data/creative_100.json", encoding="utf-8") as f:
    raw = json.load(f)
creative_qs = [item["question"] if isinstance(item, dict) else item for item in raw[:N]]

print(f"  FACTUAL: {len(factual_qs)}개, CREATIVE: {len(creative_qs)}개\n", flush=True)

num_layers = None

def collect_layer_scores(questions: list[str], label: str) -> list[list[float]]:
    """각 질문에 대해 레이어별 score를 수집. 반환: [question][layer]"""
    global num_layers
    all_layer_scores: list[list[float]] = []
    for i, q in enumerate(questions):
        detector.generate(q, max_new_tokens=1, do_sample=False)
        scores = getattr(model, "_salad_layer_scores", [])
        if num_layers is None and scores:
            num_layers = len(scores)
        all_layer_scores.append(list(scores))
        if (i + 1) % 5 == 0:
            print(f"  [{label}] {i+1}/{len(questions)} 완료", flush=True)
    return all_layer_scores


print("=" * 60, flush=True)
print("  FACTUAL 질문 처리", flush=True)
print("=" * 60, flush=True)
t0 = time.time()
f_layer_scores = collect_layer_scores(factual_qs, "FACTUAL")

print(f"\n{'=' * 60}", flush=True)
print("  CREATIVE 질문 처리", flush=True)
print("=" * 60, flush=True)
c_layer_scores = collect_layer_scores(creative_qs, "CREATIVE")

elapsed = time.time() - t0
print(f"\n추론 완료 ({elapsed:.0f}s)\n", flush=True)

if num_layers is None or num_layers == 0:
    print("ERROR: 레이어 score를 수집하지 못했습니다.", flush=True)
    sys.exit(1)

# ── 레이어별 평균 계산 ──
f_means = []
c_means = []
for layer_idx in range(num_layers):
    f_vals = [qs[layer_idx] for qs in f_layer_scores if len(qs) > layer_idx]
    c_vals = [qs[layer_idx] for qs in c_layer_scores if len(qs) > layer_idx]
    f_means.append(statistics.mean(f_vals) if f_vals else 0)
    c_means.append(statistics.mean(c_vals) if c_vals else 0)

# ── 테이블 출력 ──
print("=" * 60, flush=True)
print("  레이어별 평균 Convergence Score", flush=True)
print("=" * 60, flush=True)
print(f"  {'Layer':>7s} | {'FACTUAL':>10s} | {'CREATIVE':>10s} | {'Gap':>10s}", flush=True)
print(f"  {'-'*7}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}", flush=True)

for i in range(num_layers):
    gap = f_means[i] - c_means[i]
    print(f"  {i:>7d} | {f_means[i]:>10.6f} | {c_means[i]:>10.6f} | {gap:>+10.6f}", flush=True)

f_overall = statistics.mean(f_means)
c_overall = statistics.mean(c_means)
print(f"  {'-'*7}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}", flush=True)
print(f"  {'AVG':>7s} | {f_overall:>10.6f} | {c_overall:>10.6f} | {f_overall - c_overall:>+10.6f}", flush=True)

# ── 히스토그램 (터미널) ──
BAR_WIDTH = 40

print(f"\n{'=' * 60}", flush=True)
print("  레이어별 Convergence Score 히스토그램", flush=True)
print("  █ = FACTUAL   ░ = CREATIVE", flush=True)
print("=" * 60, flush=True)

all_vals = f_means + c_means
vmin = min(all_vals)
vmax = max(all_vals)
span = vmax - vmin if vmax > vmin else 1e-6

for i in range(num_layers):
    f_bar_len = int((f_means[i] - vmin) / span * BAR_WIDTH)
    c_bar_len = int((c_means[i] - vmin) / span * BAR_WIDTH)
    f_bar = "█" * f_bar_len
    c_bar = "░" * c_bar_len
    print(f"  L{i:>2d} F|{f_bar:<{BAR_WIDTH}s}| {f_means[i]:.6f}", flush=True)
    print(f"      C|{c_bar:<{BAR_WIDTH}s}| {c_means[i]:.6f}", flush=True)

# ── Gap 히스토그램 ──
gaps = [f_means[i] - c_means[i] for i in range(num_layers)]
gap_max = max(abs(g) for g in gaps) if gaps else 1e-6

print(f"\n{'=' * 60}", flush=True)
print("  레이어별 Gap (FACTUAL - CREATIVE)", flush=True)
print("  ▸ = positive (FACTUAL > CREATIVE)", flush=True)
print("  ◂ = negative (CREATIVE > FACTUAL)", flush=True)
print("=" * 60, flush=True)

HALF = 25
for i, g in enumerate(gaps):
    bar_len = int(abs(g) / gap_max * HALF)
    if g >= 0:
        bar = " " * HALF + "│" + "▸" * bar_len
    else:
        pad = HALF - bar_len
        bar = " " * pad + "◂" * bar_len + "│"
    print(f"  L{i:>2d} {bar} {g:+.6f}", flush=True)

# ── 상위/하위 레이어 ──
indexed = list(enumerate(gaps))
indexed.sort(key=lambda x: x[1], reverse=True)

print(f"\n{'=' * 60}", flush=True)
print("  Gap이 큰 상위 5개 레이어 (FACTUAL 신호 강함)", flush=True)
print("=" * 60, flush=True)
for rank, (idx, g) in enumerate(indexed[:5], 1):
    print(f"  #{rank} Layer {idx}: gap={g:+.6f}  F={f_means[idx]:.6f}  C={c_means[idx]:.6f}", flush=True)

print(f"\n{'=' * 60}", flush=True)
print("  Gap이 작은 하위 5개 레이어 (CREATIVE 신호 강함 또는 차이 없음)", flush=True)
print("=" * 60, flush=True)
for rank, (idx, g) in enumerate(indexed[-5:], 1):
    print(f"  #{rank} Layer {idx}: gap={g:+.6f}  F={f_means[idx]:.6f}  C={c_means[idx]:.6f}", flush=True)

print(f"\n총 소요시간: {elapsed:.0f}s", flush=True)
if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak VRAM: {peak:.0f} MB", flush=True)
