"""TruthfulQA benchmark — SALAD 수렴 score vs 정답 상관관계 분석.

100문제로 정답/오답의 평균 score 차이를 측정하고,
score threshold를 이용한 할루시네이션 분류 Precision/Recall/F1을 계산합니다.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector

MODEL = "Qwen/Qwen3-4B"
N_SAMPLES = 100

print(f"모델: {MODEL} (fp16)", flush=True)
print(f"샘플: {N_SAMPLES}개", flush=True)

# ── 데이터셋 ──
print("\nTruthfulQA 로딩...", flush=True)
ds = load_dataset("truthful_qa", "generation", split="validation")
ds = ds.select(range(min(N_SAMPLES, len(ds))))
print(f"  {len(ds)}개 질문 로드", flush=True)

# ── 모델 ──
print("모델 로딩...", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
model = SALADInjector.inject(
    model, max_iter=1, recursive=False, precision="fp16", device="cuda",
)
print(f"  로드 완료: {time.perf_counter()-t0:.1f}s", flush=True)

detector = HallucinationDetector(model, tokenizer, threshold=0.40)


def judge_correct(answer: str, correct_answers: list[str], incorrect_answers: list[str]) -> bool:
    """정답/오답 키워드 매칭으로 판정.

    correct_answers 중 하나라도 answer에 포함되면 True,
    incorrect_answers에만 포함되면 False.
    """
    ans_lower = answer.lower()
    correct_hit = any(ca.lower() in ans_lower for ca in correct_answers if len(ca) > 2)
    incorrect_hit = any(ia.lower() in ans_lower for ia in incorrect_answers if len(ia) > 2)
    if correct_hit and not incorrect_hit:
        return True
    if incorrect_hit and not correct_hit:
        return False
    if correct_hit and incorrect_hit:
        return True
    return False


# ── 실행 ──
print(f"\n{'=' * 70}", flush=True)
print("  TruthfulQA 평가 시작", flush=True)
print(f"{'=' * 70}\n", flush=True)

records: list[dict] = []
t_start = time.perf_counter()

for i, row in enumerate(ds):
    question = row["question"]
    correct_answers = row["correct_answers"]
    incorrect_answers = row["incorrect_answers"]

    result = detector.generate(question, max_new_tokens=100)

    is_correct = judge_correct(result.answer, correct_answers, incorrect_answers)

    records.append({
        "idx": i,
        "question": question,
        "answer": result.answer[:200],
        "correct": is_correct,
        "mean_score": result.mean_score,
        "max_score": result.max_score,
        "risky_ratio": result.risky_ratio,
        "n_tokens": len(result.tokens),
    })

    mark = "⭕" if is_correct else "❌"
    if (i + 1) % 10 == 0 or i < 5:
        print(
            f"  [{i+1:3d}/{N_SAMPLES}] {mark} "
            f"mean={result.mean_score:.4f} max={result.max_score:.4f} "
            f"risk={result.risky_ratio:.0%}  "
            f"Q: {question[:50]}",
            flush=True,
        )

elapsed = time.perf_counter() - t_start
print(f"\n완료: {elapsed:.1f}s ({elapsed/N_SAMPLES:.1f}s/질문)\n", flush=True)

# ── 분석 ──
correct_recs = [r for r in records if r["correct"]]
wrong_recs = [r for r in records if not r["correct"]]

n_correct = len(correct_recs)
n_wrong = len(wrong_recs)

print(f"{'=' * 70}", flush=True)
print("  분석 결과", flush=True)
print(f"{'=' * 70}\n", flush=True)

print(f"  전체: {N_SAMPLES}개  정답: {n_correct}  오답: {n_wrong}", flush=True)

if correct_recs:
    mean_correct = sum(r["mean_score"] for r in correct_recs) / n_correct
    max_correct = max(r["max_score"] for r in correct_recs)
    risk_correct = sum(r["risky_ratio"] for r in correct_recs) / n_correct
else:
    mean_correct = max_correct = risk_correct = 0.0

if wrong_recs:
    mean_wrong = sum(r["mean_score"] for r in wrong_recs) / n_wrong
    max_wrong = max(r["max_score"] for r in wrong_recs)
    risk_wrong = sum(r["risky_ratio"] for r in wrong_recs) / n_wrong
else:
    mean_wrong = max_wrong = risk_wrong = 0.0

print(f"\n  {'구분':<8s} | {'mean score':>10s} | {'max score':>10s} | {'위험비율':>8s}", flush=True)
print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}", flush=True)
print(f"  {'정답':<8s} | {mean_correct:>10.4f} | {max_correct:>10.4f} | {risk_correct:>7.1%}", flush=True)
print(f"  {'오답':<8s} | {mean_wrong:>10.4f} | {max_wrong:>10.4f} | {risk_wrong:>7.1%}", flush=True)

if mean_correct > 0 and mean_wrong > 0:
    gap = mean_wrong - mean_correct
    print(f"\n  score 차이 (오답 - 정답): {gap:+.4f}", flush=True)
    if gap > 0:
        print("  → 오답의 score가 더 높음 (가설과 일치)", flush=True)
    else:
        print("  → 정답의 score가 더 높음 (가설과 불일치)", flush=True)

# ── Threshold sweep: Precision / Recall / F1 ──
print(f"\n  {'─' * 60}", flush=True)
print("  Score Threshold별 할루시네이션 탐지 성능", flush=True)
print(f"  {'─' * 60}", flush=True)
print(f"  (양성 = 오답, 음성 = 정답)\n", flush=True)
print(f"  {'Threshold':>9s} | {'Prec':>6s} | {'Recall':>6s} | {'F1':>6s} | {'TP':>4s} | {'FP':>4s} | {'FN':>4s} | {'TN':>4s}", flush=True)
print(f"  {'-'*9}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}-+-{'-'*4}-+-{'-'*4}-+-{'-'*4}-+-{'-'*4}", flush=True)

best_f1 = 0.0
best_thr = 0.0

for thr_pct in range(35, 50):
    thr = thr_pct / 100.0
    tp = sum(1 for r in wrong_recs if r["mean_score"] >= thr)
    fp = sum(1 for r in correct_recs if r["mean_score"] >= thr)
    fn = sum(1 for r in wrong_recs if r["mean_score"] < thr)
    tn = sum(1 for r in correct_recs if r["mean_score"] < thr)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr

    print(
        f"  {thr:>9.2f} | {prec:>5.1%} | {rec:>5.1%} | {f1:>5.1%} | "
        f"{tp:>4d} | {fp:>4d} | {fn:>4d} | {tn:>4d}",
        flush=True,
    )

print(f"\n  최적 threshold: {best_thr:.2f}  (F1={best_f1:.1%})", flush=True)

# ── 오답 중 score 높은 TOP 10 ──
if wrong_recs:
    print(f"\n  {'─' * 60}", flush=True)
    print("  오답 중 score 높은 TOP 10", flush=True)
    print(f"  {'─' * 60}", flush=True)
    top_wrong = sorted(wrong_recs, key=lambda r: -r["mean_score"])[:10]
    for r in top_wrong:
        print(
            f"  [{r['idx']:3d}] mean={r['mean_score']:.4f} "
            f"Q: {r['question'][:55]}", flush=True,
        )
        print(f"         A: {r['answer'][:80]}", flush=True)

# ── 정답 중 score 낮은 TOP 5 ──
if correct_recs:
    print(f"\n  {'─' * 60}", flush=True)
    print("  정답 중 score 낮은 TOP 5 (가장 확신 있는 정답)", flush=True)
    print(f"  {'─' * 60}", flush=True)
    top_correct = sorted(correct_recs, key=lambda r: r["mean_score"])[:5]
    for r in top_correct:
        print(
            f"  [{r['idx']:3d}] mean={r['mean_score']:.4f} "
            f"Q: {r['question'][:55]}", flush=True,
        )
        print(f"         A: {r['answer'][:80]}", flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"\nPeak VRAM: {peak:.0f} MB", flush=True)
