"""SALAD 조기종료 실험 — 수렴 신호로 레이어 중간에서 추론 종료.

가설: "SALAD 수렴 신호로 레이어 중간에서
       이 추론이 충분한 답을 낼지 예측 가능한가?"

방식 A: 전체 36레이어 통과 (원본)
방식 B: 연속 5레이어 delta < 0.30 이면 조기종료 (aggressive)
방식 C: 연속 5레이어 delta < 0.25 이면 조기종료 (conservative)

Usage:
    python scripts/early_exit_experiment.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector, HallucinationDetector
from salad_kit.detector import ModelDetector

N = 20
MODEL = "Qwen/Qwen3-4B"
CONSEC = 5
THR_B = 0.30
THR_C = 0.25


class IdentityWrapper(nn.Module):
    """Qwen3 decoder layer 대체용 — hidden_states를 그대로 반환."""
    def __init__(self, original_layer: nn.Module):
        super().__init__()
        for attr in ("attention_type", "is_sliding"):
            if hasattr(original_layer, attr):
                setattr(self, attr, getattr(original_layer, attr))

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


# ── 모델 로드 ──
print("=" * 60, flush=True)
print("  SALAD 조기종료 실험", flush=True)
print(f"  모델: {MODEL}", flush=True)
print(f"  방식 B: 연속 {CONSEC}레이어 delta < {THR_B}", flush=True)
print(f"  방식 C: 연속 {CONSEC}레이어 delta < {THR_C}", flush=True)
print("=" * 60, flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
)
SALADInjector.inject(model, device="cuda")
detector = HallucinationDetector(model, tokenizer)

spec = getattr(model, "_salad_spec", None)
layers = ModelDetector.get_layers(model, spec)
num_layers = len(layers)
original_layers = list(layers)

print(f"  총 레이어: {num_layers}", flush=True)
print(f"  VRAM: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB\n", flush=True)

# ── 데이터 ──
print("데이터 준비...", flush=True)
ds = load_dataset("trivia_qa", "rc", split="validation", trust_remote_code=True)
questions = [ds[i]["question"] for i in range(N)]
gold_answers = []
for i in range(N):
    ans_list = ds[i]["answer"]["aliases"] + [ds[i]["answer"]["value"]]
    gold_answers.append([a.lower().strip() for a in ans_list])
print(f"  TriviaQA: {N}개\n", flush=True)


def check_answer(generated: str, golds: list[str]) -> bool:
    gen_lower = generated.lower().strip()
    return any(ans in gen_lower for ans in golds)


def generate_answer(q: str) -> str:
    result = detector.generate(q, max_new_tokens=80, do_sample=False, temperature=1.0)
    return result.answer


def get_layer_scores(q: str) -> list[float]:
    """1-token probe로 레이어별 delta 수집."""
    detector.generate(q, max_new_tokens=1, do_sample=False)
    return list(getattr(model, "_salad_layer_scores", []))


def find_exit_layer(scores: list[float], threshold: float) -> int | None:
    """연속 CONSEC개 레이어의 delta가 threshold 미만이면 그 시작점 반환."""
    for i in range(len(scores) - CONSEC + 1):
        if all(scores[j] < threshold for j in range(i, i + CONSEC)):
            return i
    return None


def restore_layers():
    """원본 레이어 복원."""
    for i, layer in enumerate(original_layers):
        layers[i] = layer


def apply_early_exit(exit_layer: int):
    """exit_layer 이후의 모든 레이어를 IdentityWrapper로 교체."""
    restore_layers()
    for i in range(exit_layer, num_layers):
        layers[i] = IdentityWrapper(original_layers[i])


# ── 실험 실행 ──
results_a: list[dict] = []
results_b: list[dict] = []
results_c: list[dict] = []

print("=" * 60, flush=True)
print("  질문별 실험 시작", flush=True)
print("=" * 60, flush=True)

total_t0 = time.time()

for qi, q in enumerate(questions):
    print(f"\n  Q{qi+1}/{N}: {q[:60]}...", flush=True)
    print(f"  정답: {gold_answers[qi][:3]}", flush=True)

    # Phase 1: 레이어별 score probe
    layer_scores = get_layer_scores(q)
    exit_b = find_exit_layer(layer_scores, THR_B)
    exit_c = find_exit_layer(layer_scores, THR_C)

    # 방식 A: 원본 (전체 레이어)
    restore_layers()
    t0 = time.time()
    ans_a = generate_answer(q)
    time_a = time.time() - t0
    ok_a = check_answer(ans_a, gold_answers[qi])
    results_a.append({"ans": ans_a, "ok": ok_a, "time": time_a, "exit": num_layers})
    print(f"  [A] 전체({num_layers}L) {'✓' if ok_a else '✗'} {ans_a[:70]}", flush=True)

    # 방식 B: aggressive (delta < 0.30)
    if exit_b is not None:
        apply_early_exit(exit_b)
        t0 = time.time()
        ans_b = generate_answer(q)
        time_b = time.time() - t0
        ok_b = check_answer(ans_b, gold_answers[qi])
        results_b.append({"ans": ans_b, "ok": ok_b, "time": time_b, "exit": exit_b})
        print(f"  [B] L{exit_b}에서 종료 {'✓' if ok_b else '✗'} {ans_b[:70]}", flush=True)
        restore_layers()
    else:
        results_b.append({"ans": ans_a, "ok": ok_a, "time": time_a, "exit": num_layers})
        print(f"  [B] 조기종료 없음 (전체 통과)", flush=True)

    # 방식 C: conservative (delta < 0.25)
    if exit_c is not None:
        apply_early_exit(exit_c)
        t0 = time.time()
        ans_c = generate_answer(q)
        time_c = time.time() - t0
        ok_c = check_answer(ans_c, gold_answers[qi])
        results_c.append({"ans": ans_c, "ok": ok_c, "time": time_c, "exit": exit_c})
        print(f"  [C] L{exit_c}에서 종료 {'✓' if ok_c else '✗'} {ans_c[:70]}", flush=True)
        restore_layers()
    else:
        results_c.append({"ans": ans_a, "ok": ok_a, "time": time_a, "exit": num_layers})
        print(f"  [C] 조기종료 없음 (전체 통과)", flush=True)

total_time = time.time() - total_t0
restore_layers()

# ── 최종 요약 ──
def summarize(name: str, results: list[dict]) -> tuple[int, float, float]:
    correct = sum(1 for r in results if r["ok"])
    avg_exit = sum(r["exit"] for r in results) / len(results)
    avg_time = sum(r["time"] for r in results) / len(results)
    return correct, avg_exit, avg_time


a_ok, a_exit, a_time = summarize("A", results_a)
b_ok, b_exit, b_time = summarize("B", results_b)
c_ok, c_exit, c_time = summarize("C", results_c)

b_early = sum(1 for r in results_b if r["exit"] < num_layers)
c_early = sum(1 for r in results_c if r["exit"] < num_layers)

print(f"\n{'=' * 60}", flush=True)
print("  최종 요약", flush=True)
print(f"{'=' * 60}", flush=True)
print(f"  {'방식':<25s} | {'정확도':>8s} | {'평균종료L':>8s} | {'평균시간':>8s}", flush=True)
print(f"  {'-'*25}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}", flush=True)
print(f"  {'A (원본, 전체 36L)':<25s} | {a_ok:>5d}/{N:<2d} | {a_exit:>7.1f} | {a_time:>6.1f}s", flush=True)
print(f"  {'B (aggressive <0.30)':<25s} | {b_ok:>5d}/{N:<2d} | {b_exit:>7.1f} | {b_time:>6.1f}s", flush=True)
print(f"  {'C (conservative <0.25)':<25s} | {c_ok:>5d}/{N:<2d} | {c_exit:>7.1f} | {c_time:>6.1f}s", flush=True)

print(f"\n  조기종료 발생 횟수:", flush=True)
print(f"    방식 B: {b_early}/{N} ({b_early/N:.0%})", flush=True)
print(f"    방식 C: {c_early}/{N} ({c_early/N:.0%})", flush=True)

# 핵심 지표: 조기종료했는데 정답인 비율
b_early_correct = sum(1 for r in results_b if r["exit"] < num_layers and r["ok"])
c_early_correct = sum(1 for r in results_c if r["exit"] < num_layers and r["ok"])

print(f"\n  ★ 조기종료 + 정답 비율 (핵심 지표):", flush=True)
if b_early > 0:
    print(f"    방식 B: {b_early_correct}/{b_early} ({b_early_correct/b_early:.0%})", flush=True)
else:
    print(f"    방식 B: 조기종료 없음", flush=True)
if c_early > 0:
    print(f"    방식 C: {c_early_correct}/{c_early} ({c_early_correct/c_early:.0%})", flush=True)
else:
    print(f"    방식 C: 조기종료 없음", flush=True)

# 원본 정답인데 조기종료로 오답이 된 경우
b_degraded = sum(1 for i in range(N) if results_a[i]["ok"] and not results_b[i]["ok"] and results_b[i]["exit"] < num_layers)
c_degraded = sum(1 for i in range(N) if results_a[i]["ok"] and not results_c[i]["ok"] and results_c[i]["exit"] < num_layers)

print(f"\n  ★ 조기종료로 인한 정답→오답 열화:", flush=True)
print(f"    방식 B: {b_degraded}건", flush=True)
print(f"    방식 C: {c_degraded}건", flush=True)

# 종료 레이어 분포
print(f"\n  종료 레이어 분포:", flush=True)
print(f"    방식 B: {[r['exit'] for r in results_b]}", flush=True)
print(f"    방식 C: {[r['exit'] for r in results_c]}", flush=True)

print(f"\n  총 소요시간: {total_time:.0f}s", flush=True)
if torch.cuda.is_available():
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  Peak VRAM: {peak:.0f} MB", flush=True)
