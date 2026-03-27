"""레이어 스킵 실험 — 수렴 신호가 낮은 레이어를 건너뛰고 품질/속도 비교.

1) SALAD 레이어별 score 수집 (FACTUAL 5개 + CREATIVE 5개)
2) 평균 score < threshold인 레이어를 identity로 교체
3) 원본 vs 스킵 모델로 TriviaQA 10개 답변 비교
4) 정확도 차이 + 속도 차이 출력

Usage:
    python scripts/layer_skip_experiment.py
    python scripts/layer_skip_experiment.py --threshold 0.30
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import re
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector
from salad_kit.detector import ModelDetector

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-4B")
parser.add_argument("--threshold", type=float, default=0.35,
                    help="avg score < threshold => skip")
parser.add_argument("--n", type=int, default=10, help="TriviaQA questions")
parser.add_argument("--skip-range", default="7-28",
                    help="Layer index range to consider for skipping (e.g. 7-28)")
args = parser.parse_args()

skip_lo, skip_hi = map(int, args.skip_range.split("-"))

# ── 모델 로드 ──
print("=" * 60, flush=True)
print(f"  모델: {args.model}", flush=True)
print(f"  스킵 후보: L{skip_lo}~L{skip_hi}, threshold < {args.threshold}", flush=True)
print("=" * 60, flush=True)

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
)
SALADInjector.inject(model, device="cuda")
detector = HallucinationDetector(model, tokenizer)

spec = getattr(model, "_salad_spec", None)
layers = ModelDetector.get_layers(model, spec)
num_layers = len(layers)
print(f"  총 레이어 수: {num_layers}", flush=True)
print(f"  VRAM: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB\n", flush=True)

# ── Phase 1: 레이어별 score 수집 (10개 질문) ──
print("Phase 1: 레이어별 수렴 score 수집...", flush=True)
ds = load_dataset("trivia_qa", "rc", split="validation", trust_remote_code=True)
probe_qs = [ds[i]["question"] for i in range(5)]

with open("data/creative_100.json", encoding="utf-8") as f:
    raw = json.load(f)
probe_qs += [item["question"] if isinstance(item, dict) else item for item in raw[:5]]

layer_scores_all: list[list[float]] = []
for q in probe_qs:
    detector.generate(q, max_new_tokens=1, do_sample=False)
    scores = getattr(model, "_salad_layer_scores", [])
    layer_scores_all.append(list(scores))

layer_avgs = []
for li in range(num_layers):
    vals = [qs[li] for qs in layer_scores_all if len(qs) > li]
    layer_avgs.append(statistics.mean(vals) if vals else 0)

# ── 스킵 대상 결정 ──
skip_indices: list[int] = []
for li in range(num_layers):
    if skip_lo <= li <= skip_hi and layer_avgs[li] < args.threshold:
        skip_indices.append(li)

print(f"\n  레이어별 평균 score (L{skip_lo}~L{skip_hi}):", flush=True)
print(f"  {'Layer':>7s} | {'AvgScore':>10s} | {'Skip?':>6s}", flush=True)
print(f"  {'-'*7}-+-{'-'*10}-+-{'-'*6}", flush=True)
for li in range(num_layers):
    marker = " <<<" if li in skip_indices else ""
    in_range = "  " if skip_lo <= li <= skip_hi else "  "
    print(f"  {li:>7d} | {layer_avgs[li]:>10.6f} | {'SKIP' if li in skip_indices else '':>6s}{marker}", flush=True)

print(f"\n  스킵 레이어: {skip_indices} ({len(skip_indices)}개 / {num_layers}개)", flush=True)
print(f"  스킵 비율: {len(skip_indices)/num_layers:.0%}\n", flush=True)

# ── Phase 2: TriviaQA 평가 데이터 준비 ──
eval_qs = []
eval_answers = []
for i in range(args.n):
    q = ds[i]["question"]
    ans_list = ds[i]["answer"]["aliases"] + [ds[i]["answer"]["value"]]
    eval_qs.append(q)
    eval_answers.append([a.lower().strip() for a in ans_list])

def check_answer(generated: str, gold_answers: list[str]) -> bool:
    gen_lower = generated.lower().strip()
    return any(ans in gen_lower for ans in gold_answers)

def generate_answer(q: str) -> str:
    result = detector.generate(q, max_new_tokens=80, do_sample=False, temperature=1.0)
    return result.answer


# ── Phase 3: 원본 모델 평가 ──
print("Phase 2: 원본 모델 평가...", flush=True)
original_answers: list[str] = []
original_correct = 0

t0 = time.time()
for i, q in enumerate(eval_qs):
    ans = generate_answer(q)
    original_answers.append(ans)
    correct = check_answer(ans, eval_answers[i])
    if correct:
        original_correct += 1
    print(f"  [{i+1}/{args.n}] {'✓' if correct else '✗'} {q[:50]}...", flush=True)
    print(f"          → {ans[:80]}", flush=True)
original_time = time.time() - t0
original_acc = original_correct / args.n

print(f"\n  원본 정확도: {original_correct}/{args.n} ({original_acc:.0%})", flush=True)
print(f"  원본 소요: {original_time:.1f}s ({original_time/args.n:.1f}s/q)\n", flush=True)

# ── Phase 4: 레이어 스킵 적용 ──
print("Phase 3: 레이어 스킵 적용...", flush=True)


class IdentityWrapper(nn.Module):
    """원본 레이어의 속성은 유지하면서 forward만 identity로 교체.

    Qwen3 decoder layer는 tuple이 아닌 tensor를 직접 반환하므로
    hidden_states를 그대로 반환한다.
    """
    def __init__(self, original_layer: nn.Module):
        super().__init__()
        self._original = original_layer
        for attr in ("attention_type", "is_sliding"):
            if hasattr(original_layer, attr):
                setattr(self, attr, getattr(original_layer, attr))

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


original_layers: dict[int, nn.Module] = {}
for idx in skip_indices:
    original_layers[idx] = layers[idx]
    layers[idx] = IdentityWrapper(layers[idx])

print(f"  {len(skip_indices)}개 레이어를 Identity로 교체 완료", flush=True)

# ── Phase 5: 스킵 모델 평가 ──
print("\nPhase 4: 스킵 모델 평가...", flush=True)
skip_answers: list[str] = []
skip_correct = 0

t0 = time.time()
for i, q in enumerate(eval_qs):
    ans = generate_answer(q)
    skip_answers.append(ans)
    correct = check_answer(ans, eval_answers[i])
    if correct:
        skip_correct += 1
    print(f"  [{i+1}/{args.n}] {'✓' if correct else '✗'} {q[:50]}...", flush=True)
    print(f"          → {ans[:80]}", flush=True)
skip_time = time.time() - t0
skip_acc = skip_correct / args.n

print(f"\n  스킵 정확도: {skip_correct}/{args.n} ({skip_acc:.0%})", flush=True)
print(f"  스킵 소요: {skip_time:.1f}s ({skip_time/args.n:.1f}s/q)\n", flush=True)

# ── Phase 6: 비교 결과 ──
speedup = original_time / skip_time if skip_time > 0 else 0
time_saved = (1 - skip_time / original_time) * 100 if original_time > 0 else 0

print("=" * 60, flush=True)
print("  최종 비교 결과", flush=True)
print("=" * 60, flush=True)
print(f"  {'':>20s} | {'원본':>10s} | {'스킵':>10s} | {'차이':>10s}", flush=True)
print(f"  {'-'*20}-+-{'-'*10}-+-{'-'*10}-+-{'-'*10}", flush=True)
print(f"  {'정확도':<20s} | {original_acc:>9.0%} | {skip_acc:>9.0%} | {skip_acc - original_acc:>+9.0%}", flush=True)
print(f"  {'총 소요(s)':<20s} | {original_time:>9.1f} | {skip_time:>9.1f} | {skip_time - original_time:>+9.1f}", flush=True)
print(f"  {'질문당 소요(s)':<20s} | {original_time/args.n:>9.2f} | {skip_time/args.n:>9.2f} | {skip_time/args.n - original_time/args.n:>+9.2f}", flush=True)
print(f"  {'속도 향상':<20s} | {'—':>10s} | {speedup:>9.2f}x | {time_saved:>+8.1f}%", flush=True)

print(f"\n  스킵 레이어: {skip_indices}", flush=True)
print(f"  스킵 수: {len(skip_indices)}/{num_layers} ({len(skip_indices)/num_layers:.0%})", flush=True)
print(f"  Threshold: < {args.threshold}", flush=True)

print(f"\n{'=' * 60}", flush=True)
print("  질문별 상세 비교", flush=True)
print("=" * 60, flush=True)
for i in range(args.n):
    o_ok = check_answer(original_answers[i], eval_answers[i])
    s_ok = check_answer(skip_answers[i], eval_answers[i])
    status = "동일" if o_ok == s_ok else ("열화" if o_ok and not s_ok else "개선")
    print(f"\n  Q{i+1}: {eval_qs[i][:60]}", flush=True)
    print(f"  정답: {eval_answers[i][:3]}", flush=True)
    print(f"  원본: {'✓' if o_ok else '✗'} {original_answers[i][:80]}", flush=True)
    print(f"  스킵: {'✓' if s_ok else '✗'} {skip_answers[i][:80]}", flush=True)
    print(f"  판정: {status}", flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"\nPeak VRAM: {peak:.0f} MB", flush=True)
