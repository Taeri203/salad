"""SALAD Kit — 재귀 추론 비교 테스트.

같은 질문을 재귀 횟수별(1, 3, 5)로 돌려서
프롬프트 레벨 자기 개선(Self-Refinement)으로
답변이 어떻게 달라지는지 나란히 출력합니다.

SALAD ConvergenceGate는 모니터링 모드(max_iter=1)로 동작하여
각 라운드별 수렴 메트릭을 수집합니다.

Usage::

    python examples/compare_recursive.py
    python examples/compare_recursive.py --model Qwen/Qwen3-0.6B
    python examples/compare_recursive.py --rounds 1 3 5 8
"""

from __future__ import annotations

import argparse
import sys
import time

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector

REFINE_PROMPT = "위 답변을 더 정확하고 깊이 있게 개선해줘."


def build_chat_input(
    tokenizer,
    question: str,
    prev_answer: str | None = None,
    device: torch.device | str = "cpu",
) -> tuple[dict, int]:
    if prev_answer is None:
        messages = [{"role": "user", "content": question}]
    else:
        messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": prev_answer},
            {"role": "user", "content": REFINE_PROMPT},
        ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    return inputs, inputs["input_ids"].shape[1]


def generate_with_n_rounds(
    model: torch.nn.Module,
    tokenizer,
    question: str,
    n_rounds: int,
    max_new_tokens: int = 200,
) -> dict:
    dev = next(model.parameters()).device
    prev_answer: str | None = None
    round_details: list[dict] = []

    for r in range(1, n_rounds + 1):
        print(f"    (R{r}/{n_rounds} 생성중...)", end="", flush=True)
        inputs, input_len = build_chat_input(
            tokenizer, question, prev_answer, device=dev,
        )

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_k=20,
                top_p=0.95,
                repetition_penalty=1.5,
            )
        elapsed = time.perf_counter() - t0
        print(f" {elapsed:.1f}s", flush=True)

        new_ids = output_ids[0][input_len:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        score = float(getattr(model, "_salad_last_convergence_score", 0.0))
        mean_iter = float(getattr(model, "_salad_last_mean_iter", 1.0))

        round_details.append({
            "round": r,
            "text": generated,
            "score": score,
            "mean_iter": mean_iter,
            "elapsed": elapsed,
            "input_tokens": input_len,
            "output_tokens": len(new_ids),
        })

        prev_answer = generated

    return {
        "final_text": round_details[-1]["text"],
        "rounds": round_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SALAD Kit 재귀 추론 비교")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument(
        "--rounds", type=int, nargs="+", default=[1, 3, 5],
    )
    parser.add_argument("--questions", nargs="+", default=None)
    args = parser.parse_args()

    questions = args.questions or [
        "지구는 왜 둥근가요?",
        "파이썬에서 리스트를 역순으로 정렬하려면?",
        "사랑이란 무엇인가요?",
    ]

    print(f"모델      : {args.model}")
    print(f"dtype     : float16")
    print(f"SALAD     : 모니터링 모드 (max_iter=1)")
    print(f"재귀 방식 : 프롬프트 레벨 Self-Refinement")
    print(f"생성      : temp=0.6, top_k=20, top_p=0.95, rep_penalty=1.5")
    print(f"재귀 비교 : {args.rounds}회")
    print(f"질문 수   : {len(questions)}")
    print()

    print("모델 로딩 중 ...", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, trust_remote_code=True,
    )
    print(f"  모델 로드 완료 ({time.perf_counter()-t_load:.1f}s)", flush=True)

    print("SALAD Kit 주입 중 (모니터링 모드) ...", flush=True)
    model = SALADInjector.inject(
        model,
        max_iter=1,
        recursive=False,
        device=args.device if torch.cuda.is_available() else None,
        precision="fp16",
    )
    print("준비 완료.\n", flush=True)

    for qi, q in enumerate(questions, 1):
        print(f"{'=' * 70}")
        print(f"  질문 {qi}/{len(questions)}: {q}")
        print(f"{'=' * 70}")

        for n in args.rounds:
            result = generate_with_n_rounds(
                model, tokenizer, q,
                n_rounds=n,
                max_new_tokens=args.max_new_tokens,
            )

            last = result["rounds"][-1]
            total_time = sum(r["elapsed"] for r in result["rounds"])
            total_out_tok = sum(r["output_tokens"] for r in result["rounds"])
            print(
                f"\n  [재귀 {n}회]  "
                f"score={last['score']:.4f}  "
                f"총 tokens={total_out_tok}  "
                f"time={total_time:.1f}s"
            )
            print(f"  {'─' * 66}")

            answer = result["final_text"]
            if len(answer) > 800:
                answer = answer[:800] + " ..."
            for line in answer.split("\n"):
                print(f"  {line}")

            if n == args.rounds[-1]:
                print()
                print("  라운드별 추이:")
                for rd in result["rounds"]:
                    preview = rd["text"][:80].replace("\n", " ")
                    if len(rd["text"]) > 80:
                        preview += "…"
                    tps = rd["output_tokens"] / rd["elapsed"] if rd["elapsed"] > 0 else 0
                    print(
                        f"    R{rd['round']}: "
                        f"score={rd['score']:.4f}  "
                        f"{rd['input_tokens']}→{rd['output_tokens']}tok  "
                        f"{tps:.1f}tok/s  "
                        f"({rd['elapsed']:.1f}s)"
                    )
                    print(f'         "{preview}"')

        print()

    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Peak VRAM: {peak:.0f} MB")


if __name__ == "__main__":
    main()
