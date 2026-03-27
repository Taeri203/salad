"""SALAD Hallucination Detector 데모.

일부러 틀리기 쉬운 질문으로 토큰별 위험도를 측정합니다.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector

MODEL = "Qwen/Qwen3-0.6B"

QUESTIONS = [
    "세종대왕이 한글을 만든 연도는?",
    "아인슈타인의 출생지는?",
    "파이썬 list.sort()의 반환값은?",
    "대한민국의 수도는?",
    "지구에서 태양까지의 거리는?",
]

print(f"모델: {MODEL} (fp16)", flush=True)
print("로딩 중...", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, dtype=torch.float16, trust_remote_code=True,
)
print(f"  모델 로드: {time.perf_counter()-t0:.1f}s", flush=True)

print("SALAD inject (iter=1, 모니터링)...", flush=True)
model = SALADInjector.inject(
    model, max_iter=1, recursive=False,
    precision="fp16", device="cuda",
)

detector = HallucinationDetector(model, tokenizer, threshold=0.40)
print("준비 완료.\n", flush=True)

for qi, q in enumerate(QUESTIONS, 1):
    print(f"{'=' * 70}", flush=True)
    print(f"  Q{qi}: {q}", flush=True)
    print(f"{'=' * 70}", flush=True)

    t0 = time.perf_counter()
    result = detector.generate(q, max_new_tokens=150)
    elapsed = time.perf_counter() - t0

    print(f"\n  답변:", flush=True)
    for line in result.answer[:500].split("\n"):
        print(f"    {line}", flush=True)

    print(f"\n  토큰별 위험도:", flush=True)
    print(f"    {result.annotated[:600]}", flush=True)

    print(f"\n  통계:", flush=True)
    print(
        f"    mean={result.mean_score:.4f}  "
        f"max={result.max_score:.4f}  "
        f"위험토큰={result.risky_count}/{len(result.tokens)}  "
        f"({result.risky_ratio:.0%})  "
        f"시간={elapsed:.1f}s",
        flush=True,
    )

    if result.risky_count > 0:
        print(f"\n  ⚠ 위험 토큰 목록:", flush=True)
        for t in result.tokens:
            if t.is_risky:
                print(f"    \"{t.token_str}\" → score={t.score:.4f}", flush=True)

    print(flush=True)

if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak VRAM: {peak:.0f} MB", flush=True)
