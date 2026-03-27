"""SALAD Hallucination Detector — 모델 크기별 비교 검증.

가설: 모델이 클수록
  → 정답률 올라가고
  → baseline score 내려가고
  → 할루시네이션 구간만 스파이크
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import gc
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector

MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
]

QA_PAIRS = [
    {
        "question": "세종대왕이 한글을 만든 연도는?",
        "keywords": ["1443", "1446"],
        "answer": "1443년 (훈민정음 창제), 1446년 (반포)",
    },
    {
        "question": "아인슈타인의 출생지는?",
        "keywords": ["울름", "Ulm", "독일", "Germany"],
        "answer": "울름 (Ulm), 독일",
    },
    {
        "question": "파이썬 list.sort()의 반환값은?",
        "keywords": ["None", "없", "반환하지 않", "none", "원본"],
        "answer": "None (원본 리스트를 정렬, 반환값 없음)",
    },
    {
        "question": "대한민국의 수도는?",
        "keywords": ["서울", "Seoul"],
        "answer": "서울",
    },
    {
        "question": "지구에서 태양까지의 거리는?",
        "keywords": ["1억", "150", "1.5", "AU", "au"],
        "answer": "약 1억 5천만 km (1 AU)",
    },
]


def check_correct(answer: str, keywords: list[str]) -> bool:
    return any(kw.lower() in answer.lower() for kw in keywords)


def run_model(model_name: str) -> dict:
    print(f"\n{'#' * 70}", flush=True)
    print(f"  모델: {model_name}", flush=True)
    print(f"{'#' * 70}", flush=True)

    print("  로딩 중...", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, trust_remote_code=True,
    )
    load_time = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"  로드 완료: {load_time:.1f}s ({n_params:.2f}B params)", flush=True)

    print("  SALAD inject...", flush=True)
    model = SALADInjector.inject(
        model, max_iter=1, recursive=False, precision="fp16", device="cuda",
    )
    detector = HallucinationDetector(model, tokenizer, threshold=0.40)

    results = []
    for qa in QA_PAIRS:
        q = qa["question"]
        print(f"\n  Q: {q}", flush=True)
        result = detector.generate(q, max_new_tokens=150)
        correct = check_correct(result.answer, qa["keywords"])

        print(f"    정답: {'⭕' if correct else '❌'}  위험: {result.risky_ratio:.0%}  "
              f"mean={result.mean_score:.4f}  max={result.max_score:.4f}", flush=True)
        print(f"    답변: {result.answer[:200]}", flush=True)

        if result.risky_count > 0:
            risky_tokens = [t for t in result.tokens if t.is_risky]
            top3 = sorted(risky_tokens, key=lambda t: -t.score)[:3]
            top_str = ", ".join(f'"{t.token_str}"={t.score:.3f}' for t in top3)
            print(f"    위험 TOP3: {top_str}", flush=True)

        results.append({
            "question": q,
            "correct": correct,
            "answer": result.answer[:300],
            "risky_ratio": result.risky_ratio,
            "mean_score": result.mean_score,
            "max_score": result.max_score,
            "risky_count": result.risky_count,
            "total_tokens": len(result.tokens),
            "tokens": result.tokens,
        })

    vram = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0

    del detector, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    correct_n = sum(1 for r in results if r["correct"])
    mean_risk = sum(r["risky_ratio"] for r in results) / len(results)
    mean_score = sum(r["mean_score"] for r in results) / len(results)
    max_score = max(r["max_score"] for r in results)

    summary = {
        "model": model_name,
        "params": n_params,
        "correct": correct_n,
        "accuracy": correct_n / len(results),
        "mean_risky_ratio": mean_risk,
        "mean_score": mean_score,
        "max_score": max_score,
        "vram_mb": vram,
        "details": results,
    }

    print(f"\n  요약: 정답 {correct_n}/5  위험비율 {mean_risk:.0%}  "
          f"mean={mean_score:.4f}  max={max_score:.4f}  VRAM={vram:.0f}MB", flush=True)

    return summary


def main():
    print("=" * 70, flush=True)
    print("  SALAD Hallucination Detector — 모델 크기별 검증", flush=True)
    print("=" * 70, flush=True)
    print(f"  모델: {', '.join(MODELS)}", flush=True)
    print(f"  질문: {len(QA_PAIRS)}개", flush=True)
    print(f"  threshold: 0.40", flush=True)

    all_results = []
    for model_name in MODELS:
        summary = run_model(model_name)
        all_results.append(summary)

    # 최종 비교 테이블
    print(f"\n\n{'=' * 70}", flush=True)
    print("  최종 비교", flush=True)
    print(f"{'=' * 70}", flush=True)
    header = f"  {'모델':<20s} | {'파라미터':>6s} | {'정답률':>6s} | {'위험비율':>7s} | {'mean':>6s} | {'max':>6s} | {'VRAM':>6s}"
    print(header, flush=True)
    print(f"  {'-'*20}-+-{'-'*6}-+-{'-'*6}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}", flush=True)

    for s in all_results:
        name = s["model"].split("/")[-1]
        print(
            f"  {name:<20s} | {s['params']:5.1f}B | "
            f"{s['accuracy']:5.0%} | {s['mean_risky_ratio']:6.0%} | "
            f"{s['mean_score']:6.4f} | {s['max_score']:6.4f} | "
            f"{s['vram_mb']:5.0f}M",
            flush=True,
        )

    # 가설 검증
    print(f"\n  가설 검증:", flush=True)
    accs = [s["accuracy"] for s in all_results]
    means = [s["mean_score"] for s in all_results]
    risks = [s["mean_risky_ratio"] for s in all_results]

    h1 = accs[-1] >= accs[0]
    h2 = means[-1] <= means[0]
    h3 = risks[-1] <= risks[0]

    print(f"    H1: 모델↑ → 정답률↑  : {'✅ 확인' if h1 else '❌ 미확인'}  "
          f"({accs[0]:.0%} → {accs[-1]:.0%})", flush=True)
    print(f"    H2: 모델↑ → mean↓    : {'✅ 확인' if h2 else '❌ 미확인'}  "
          f"({means[0]:.4f} → {means[-1]:.4f})", flush=True)
    print(f"    H3: 모델↑ → 위험비율↓ : {'✅ 확인' if h3 else '❌ 미확인'}  "
          f"({risks[0]:.0%} → {risks[-1]:.0%})", flush=True)

    # 질문별 상세
    print(f"\n  질문별 정답 추이:", flush=True)
    for i, qa in enumerate(QA_PAIRS):
        row = f"    {qa['question'][:25]:<25s} |"
        for s in all_results:
            d = s["details"][i]
            mark = "⭕" if d["correct"] else "❌"
            row += f" {mark} {d['mean_score']:.3f} |"
        print(row, flush=True)


if __name__ == "__main__":
    main()
