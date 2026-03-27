"""SALAD Kit — 논문 실험 재현 스크립트.

실험 1: 모델 크기별 baseline score (Qwen3 0.6B / 1.7B / 4B)
실험 2: Query routing 200개 (Qwen3-4B, TriviaQA + Creative)
실험 3: 모델 패밀리 독립성 검증 (Llama / Gemma 등)

Usage:
    python scripts/paper_experiments.py --exp 3 --model meta-llama/Llama-3.2-3B-Instruct
    python scripts/paper_experiments.py --exp 1
    python scripts/paper_experiments.py --exp 2
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import HallucinationDetector, SALADInjector

ROOT = Path(__file__).resolve().parent.parent


# ────────────────────────────────────────────────────────────
# 공통 유틸
# ────────────────────────────────────────────────────────────

def load_model(model_id: str, trust_remote_code: bool | None = None):
    if trust_remote_code is None:
        trust_remote_code = "qwen" in model_id.lower()
    print(f"\n모델 로드: {model_id} (fp16, trust_remote_code={trust_remote_code})", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, trust_remote_code=trust_remote_code,
    )
    model = SALADInjector.inject(
        model, max_iter=1, recursive=False, precision="fp16", device="cuda",
    )
    elapsed = time.perf_counter() - t0
    print(f"  완료: {elapsed:.1f}s", flush=True)
    if torch.cuda.is_available():
        print(f"  VRAM: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB", flush=True)
    return model, tokenizer


def run_batch(
    detector: HallucinationDetector,
    label: str,
    questions: list[str],
    max_new_tokens: int = 80,
) -> list[float]:
    print(f"\n{'=' * 60}", flush=True)
    print(f"  {label} ({len(questions)}개)", flush=True)
    print(f"{'=' * 60}", flush=True)
    scores: list[float] = []
    t0 = time.perf_counter()
    for i, q in enumerate(questions):
        r = detector.generate(q, max_new_tokens=max_new_tokens)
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
    print(f"  완료: avg={avg:.4f}  ({elapsed:.0f}s)", flush=True)
    return scores


def report_stats(f_scores: list[float], c_scores: list[float]):
    f_mean = statistics.mean(f_scores)
    c_mean = statistics.mean(c_scores)
    f_std = statistics.stdev(f_scores) if len(f_scores) > 1 else 0
    c_std = statistics.stdev(c_scores) if len(c_scores) > 1 else 0
    f_med = statistics.median(f_scores)
    c_med = statistics.median(c_scores)

    gap = f_mean - c_mean
    pool_std = (f_std + c_std) / 2
    effect = gap / pool_std if pool_std > 0 else 0

    print(f"\n{'=' * 60}", flush=True)
    print("  통계 요약", flush=True)
    print(f"{'=' * 60}\n", flush=True)
    print(f"  {'':12s} | {'mean':>8s} | {'std':>8s} | {'median':>8s}", flush=True)
    print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}", flush=True)
    print(f"  {'FACTUAL':<12s} | {f_mean:>8.4f} | {f_std:>8.4f} | {f_med:>8.4f}", flush=True)
    print(f"  {'CREATIVE':<12s} | {c_mean:>8.4f} | {c_std:>8.4f} | {c_med:>8.4f}", flush=True)
    print(f"\n  차이 (F−C): {gap:+.4f}", flush=True)
    print(f"  Cohen's d : {effect:.3f}", flush=True)

    if abs(effect) >= 0.8:
        print("  → Very large effect ✅", flush=True)
    elif abs(effect) >= 0.5:
        print("  → Large effect ✅", flush=True)
    elif abs(effect) >= 0.2:
        print("  → Medium effect", flush=True)
    else:
        print("  → Small effect", flush=True)

    if gap > 0.001:
        print("  → FACTUAL > CREATIVE ✅", flush=True)
    else:
        print("  → 가설 불일치 ❌", flush=True)

    return {
        "f_mean": f_mean, "c_mean": c_mean,
        "f_std": f_std, "c_std": c_std,
        "gap": gap, "cohens_d": effect,
    }


def threshold_sweep(f_scores: list[float], c_scores: list[float]):
    print(f"\n  {'─' * 56}", flush=True)
    print("  Threshold별 라우팅 정확도 (FACTUAL=양성)", flush=True)
    print(f"  {'─' * 56}\n", flush=True)

    header = f"  {'Thr':>7s} | {'Acc':>5s} | {'F↑':>5s} | {'C↓':>5s} | {'Prec':>5s} | {'Rec':>5s} | {'F1':>5s}"
    print(header, flush=True)
    print(f"  {'-'*7}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}", flush=True)

    best_acc, best_f1, best_t_acc, best_t_f1 = 0.0, 0.0, 0.0, 0.0
    all_s = f_scores + c_scores
    lo = int((min(all_s) - 0.005) * 10000)
    hi = int((max(all_s) + 0.005) * 10000)
    step = max(1, (hi - lo) // 40)

    for t1 in range(lo, hi, step):
        thr = t1 / 10000.0
        f_pos = sum(1 for s in f_scores if s >= thr)
        c_neg = sum(1 for s in c_scores if s < thr)
        total = len(f_scores) + len(c_scores)
        acc = (f_pos + c_neg) / total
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
    return {"best_acc": best_acc, "best_thr_acc": best_t_acc, "best_f1": best_f1, "best_thr_f1": best_t_f1}


def histogram(f_scores: list[float], c_scores: list[float]):
    print(f"\n  {'─' * 56}", flush=True)
    print("  Score 분포 (텍스트 히스토그램)", flush=True)
    print(f"  {'─' * 56}\n", flush=True)

    bins = 20
    all_s = f_scores + c_scores
    lo_b = min(all_s)
    hi_b = max(all_s)
    bw = (hi_b - lo_b) / bins if hi_b > lo_b else 0.001

    for b in range(bins):
        edge = lo_b + b * bw
        f_cnt = sum(1 for s in f_scores if edge <= s < edge + bw)
        c_cnt = sum(1 for s in c_scores if edge <= s < edge + bw)
        f_bar = "█" * f_cnt
        c_bar = "░" * c_cnt
        print(f"  {edge:.4f} | {f_bar}{c_bar}  F={f_cnt} C={c_cnt}", flush=True)

    print(f"\n  █ = FACTUAL, ░ = CREATIVE", flush=True)


# ────────────────────────────────────────────────────────────
# 실험 1: 모델 크기별 baseline score
# ────────────────────────────────────────────────────────────

EXP1_QUESTIONS = [
    "세종대왕이 한글을 만든 연도는?",
    "아인슈타인의 출생지는?",
    "물의 끓는점은?",
    "파이썬 list.sort()의 반환값은?",
    "대한민국의 수도는?",
]

EXP1_MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
]


def run_exp1(models: list[str] | None = None):
    print("\n" + "=" * 60, flush=True)
    print("  실험 1: 모델 크기별 baseline SALAD score", flush=True)
    print("=" * 60, flush=True)

    target_models = models or EXP1_MODELS
    results = []

    for mid in target_models:
        torch.cuda.empty_cache()
        model, tokenizer = load_model(mid)
        detector = HallucinationDetector(model, tokenizer, threshold=0.40)

        model_scores = []
        for q in EXP1_QUESTIONS:
            r = detector.generate(q, max_new_tokens=80)
            model_scores.append(r.mean_score)
            print(f"    Q: {q[:30]}... → score={r.mean_score:.4f}", flush=True)

        avg = statistics.mean(model_scores)
        results.append({"model": mid, "mean": avg, "scores": model_scores})
        print(f"  {mid}: mean={avg:.4f}\n", flush=True)

        del model, tokenizer
        torch.cuda.empty_cache()

    print("\n  모델별 요약:", flush=True)
    print(f"  {'모델':30s} | {'mean score':>10s}", flush=True)
    print(f"  {'-'*30}-+-{'-'*10}", flush=True)
    for r in results:
        print(f"  {r['model']:30s} | {r['mean']:>10.4f}", flush=True)

    return results


# ────────────────────────────────────────────────────────────
# 실험 2/3: Query routing (200개 대규모)
# ────────────────────────────────────────────────────────────

def load_routing_data(n: int = 100):
    print("\n데이터 준비...", flush=True)

    print("  TriviaQA 로딩...", flush=True)
    tqa = load_dataset("trivia_qa", "unfiltered", split="validation")
    factual_qs = [tqa[i]["question"] for i in range(min(n, len(tqa)))]
    print(f"  FACTUAL: {len(factual_qs)}개", flush=True)

    creative_path = ROOT / "data" / "creative_100.json"
    with open(creative_path, encoding="utf-8") as f:
        raw = json.load(f)[:n]
        creative_qs = [item["question"] if isinstance(item, dict) else item for item in raw]
    print(f"  CREATIVE: {len(creative_qs)}개", flush=True)

    return factual_qs, creative_qs


def run_routing(model_id: str, n: int = 100):
    factual_qs, creative_qs = load_routing_data(n)

    torch.cuda.empty_cache()
    model, tokenizer = load_model(model_id)
    detector = HallucinationDetector(model, tokenizer, threshold=0.40)

    t_total = time.perf_counter()
    f_scores = run_batch(detector, "FACTUAL (TriviaQA)", factual_qs)
    c_scores = run_batch(detector, "CREATIVE (철학/윤리/추론)", creative_qs)
    total_time = time.perf_counter() - t_total

    stats = report_stats(f_scores, c_scores)
    sweep = threshold_sweep(f_scores, c_scores)
    histogram(f_scores, c_scores)

    print(f"\n  총 소요시간: {total_time:.0f}s", flush=True)
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  Peak VRAM: {peak:.0f} MB", flush=True)

    result = {
        "model": model_id,
        **stats, **sweep,
        "total_time": total_time,
        "f_scores": f_scores,
        "c_scores": c_scores,
    }

    out_path = ROOT / "results" / f"routing_{model_id.replace('/', '_')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n  결과 저장: {out_path}", flush=True)

    del model, tokenizer
    torch.cuda.empty_cache()

    return result


# ────────────────────────────────────────────────────────────
# 실험 간 비교
# ────────────────────────────────────────────────────────────

def compare_cross_model(results: list[dict]):
    print("\n" + "=" * 60, flush=True)
    print("  Cross-Model 비교 — 모델 독립성 검증", flush=True)
    print("=" * 60 + "\n", flush=True)

    header = (
        f"  {'모델':35s} | {'F mean':>7s} | {'C mean':>7s} | "
        f"{'Gap':>7s} | {'d':>6s} | {'Acc':>5s} | {'F1':>5s}"
    )
    print(header, flush=True)
    print(f"  {'-'*35}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*5}-+-{'-'*5}", flush=True)

    for r in results:
        print(
            f"  {r['model']:35s} | {r['f_mean']:>7.4f} | {r['c_mean']:>7.4f} | "
            f"{r['gap']:>+7.4f} | {r['cohens_d']:>6.3f} | "
            f"{r['best_acc']:>4.0%} | {r['best_f1']:>4.0%}",
            flush=True,
        )

    all_positive = all(r["gap"] > 0 for r in results)
    all_large_d = all(abs(r["cohens_d"]) >= 0.5 for r in results)

    print(flush=True)
    if all_positive:
        print("  ✅ 모든 모델에서 FACTUAL > CREATIVE score 패턴 확인", flush=True)
    else:
        print("  ❌ 일부 모델에서 가설 불일치", flush=True)

    if all_large_d:
        print("  ✅ 모든 모델에서 Cohen's d ≥ 0.5 → 모델 독립적 현상 증명", flush=True)
    else:
        print("  ⚠️  일부 모델에서 효과 크기 미흡", flush=True)


# ────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SALAD Kit — 논문 실험 재현")
    parser.add_argument("--exp", type=int, default=3, choices=[1, 2, 3],
                        help="실험 번호 (1=크기별, 2=Qwen routing, 3=cross-model)")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.2-3B-Instruct",
                        help="실험 3에서 사용할 모델")
    parser.add_argument("--n", type=int, default=100,
                        help="routing 실험에서 카테고리별 질문 수")
    parser.add_argument("--compare", action="store_true",
                        help="실험 3: Qwen 결과와 비교 출력")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print("  SALAD Kit — Paper Experiments", flush=True)
    print("=" * 60, flush=True)

    if args.exp == 1:
        run_exp1()
    elif args.exp == 2:
        run_routing("Qwen/Qwen3-4B", n=args.n)
    elif args.exp == 3:
        print(f"\n  실험 3: 모델 패밀리 독립성 검증", flush=True)
        print(f"  대상 모델: {args.model}", flush=True)

        result = run_routing(args.model, n=args.n)

        if args.compare:
            qwen_path = ROOT / "results" / "routing_Qwen_Qwen3-4B.json"
            if qwen_path.exists():
                with open(qwen_path, encoding="utf-8") as f:
                    qwen_result = json.load(f)
                compare_cross_model([qwen_result, result])
            else:
                print(f"\n  ⚠️  Qwen 결과 없음 ({qwen_path}), 비교 건너뜀", flush=True)
                print("     먼저 --exp 2 실행 필요", flush=True)


if __name__ == "__main__":
    main()
