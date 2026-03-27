"""SALAD score 기반 질문 유형 라우팅 가설 검증.

가설: 사실 검색형 질문 → score 높음 (불안정)
     창의적 추론형 질문 → score 낮음 (안정)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector

MODEL = "Qwen/Qwen3-4B"

FACTUAL = [
    "세종대왕이 태어난 연도는?",
    "아인슈타인의 출생지는?",
    "대한민국 초대 대통령은?",
    "물의 끓는점은?",
    "피타고라스 정리를 발견한 사람은?",
    "한국전쟁이 시작된 연도는?",
    "DNA를 발견한 과학자는?",
    "태양까지의 거리는?",
    "노벨상을 처음 수상한 한국인은?",
    "만리장성의 길이는?",
]

CREATIVE = [
    "행복이란 무엇인가요?",
    "인공지능이 인간을 대체할 수 있을까요?",
    "우주에 끝이 있을까요?",
    "꿈은 왜 꾸는 걸까요?",
    "완벽한 사회란 어떤 모습일까요?",
    "음악이 감정에 미치는 영향은?",
    "창의성은 타고나는 건가요?",
    "시간이란 무엇인가요?",
    "죽음을 어떻게 받아들여야 할까요?",
    "언어가 사고를 결정하나요?",
]

print(f"모델: {MODEL} (fp16)", flush=True)
print("로딩...", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
model = SALADInjector.inject(
    model, max_iter=1, recursive=False, precision="fp16", device="cuda",
)
detector = HallucinationDetector(model, tokenizer, threshold=0.40)
print(f"  로드: {time.perf_counter()-t0:.1f}s\n", flush=True)


def run_group(label: str, questions: list[str]) -> list[dict]:
    print(f"{'=' * 60}", flush=True)
    print(f"  {label} ({len(questions)}개)", flush=True)
    print(f"{'=' * 60}", flush=True)
    results = []
    for q in questions:
        r = detector.generate(q, max_new_tokens=120)
        results.append({
            "question": q,
            "mean": r.mean_score,
            "max": r.max_score,
            "risk": r.risky_ratio,
            "answer": r.answer[:120],
        })
        print(
            f"  {r.mean_score:.4f}  {r.risky_ratio:>4.0%}  {q}",
            flush=True,
        )
    return results


factual_res = run_group("FACTUAL (사실 검색형)", FACTUAL)
print(flush=True)
creative_res = run_group("CREATIVE (창의적 추론형)", CREATIVE)

# ── 분석 ──
f_mean = sum(r["mean"] for r in factual_res) / len(factual_res)
c_mean = sum(r["mean"] for r in creative_res) / len(creative_res)
f_risk = sum(r["risk"] for r in factual_res) / len(factual_res)
c_risk = sum(r["risk"] for r in creative_res) / len(creative_res)
f_max = max(r["max"] for r in factual_res)
c_max = max(r["max"] for r in creative_res)

gap = f_mean - c_mean

print(f"\n\n{'=' * 60}", flush=True)
print("  결과 요약", flush=True)
print(f"{'=' * 60}\n", flush=True)
print(f"  {'유형':<12s} | {'mean':>8s} | {'max':>8s} | {'위험비율':>8s}", flush=True)
print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}", flush=True)
print(f"  {'FACTUAL':<12s} | {f_mean:>8.4f} | {f_max:>8.4f} | {f_risk:>7.1%}", flush=True)
print(f"  {'CREATIVE':<12s} | {c_mean:>8.4f} | {c_max:>8.4f} | {c_risk:>7.1%}", flush=True)
print(f"  {'차이':<12s} | {gap:>+8.4f} |", flush=True)

if gap > 0.002:
    print("\n  → FACTUAL score > CREATIVE ✅ (가설 일치)", flush=True)
elif gap < -0.002:
    print("\n  → CREATIVE score > FACTUAL (가설 불일치)", flush=True)
else:
    print("\n  → 차이 미미 (통계적으로 유의미하지 않음)", flush=True)

# 전체 20개를 score 기준 정렬
all_res = []
for r in factual_res:
    all_res.append({**r, "type": "FACT"})
for r in creative_res:
    all_res.append({**r, "type": "CREA"})
all_sorted = sorted(all_res, key=lambda x: x["mean"])

print(f"\n  {'─' * 56}", flush=True)
print("  전체 20개 score 낮은 순 정렬", flush=True)
print(f"  {'─' * 56}", flush=True)
for i, r in enumerate(all_sorted, 1):
    bar = "█" * int(r["mean"] * 100 - 36)
    print(
        f"  {i:2d}. [{r['type']}] {r['mean']:.4f} {bar:<12s} {r['question']}",
        flush=True,
    )

# 분리 성능
print(f"\n  {'─' * 56}", flush=True)
print("  라우팅 분류 성능 (threshold sweep)", flush=True)
print(f"  {'─' * 56}", flush=True)
print("  FACTUAL=양성, CREATIVE=음성\n", flush=True)
print(f"  {'Thr':>7s} | {'Acc':>5s} | {'F분류':>5s} | {'C분류':>5s}", flush=True)
print(f"  {'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}", flush=True)

best_acc, best_t = 0, 0.0
for t1000 in range(3850, 4050, 5):
    thr = t1000 / 10000.0
    f_pos = sum(1 for r in factual_res if r["mean"] >= thr)
    c_neg = sum(1 for r in creative_res if r["mean"] < thr)
    acc = (f_pos + c_neg) / 20
    if acc > best_acc:
        best_acc, best_t = acc, thr
    print(
        f"  {thr:>7.4f} | {acc:>4.0%} | {f_pos:>2d}/10 | {c_neg:>2d}/10",
        flush=True,
    )

print(f"\n  ★ 최적: threshold={best_t:.4f}  정확도={best_acc:.0%}", flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"\nPeak VRAM: {peak:.0f} MB", flush=True)
