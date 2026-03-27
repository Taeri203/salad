"""Convergence-Guided Self-Play: 수렴 속도로 스스로를 가르치는 학습."""

import torch
import torch.nn.functional as F
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")


def generate_with_convergence(model, text, device, temperature=1.0):
    """
    답변 생성 + 총 수렴 횟수 반환
    returns: (answer, total_iter_count)
    """
    model.eval()
    with torch.no_grad():
        answer, iter_counts = model.generate(
            text,
            device=device,
            temperature=temperature,
            return_iter_counts=True,
        )
    return answer, sum(iter_counts)


def self_play_session(
    model,
    questions: list,
    device: str,
    n_candidates: int = 5,
    temperatures: list | None = None,
):
    """
    질문마다 n_candidates개 답변 생성
    수렴 속도로 순위 매김
    최고/최악 쌍 반환
    """
    if temperatures is None:
        temperatures = [0.5, 0.7, 0.9, 1.1, 1.3]

    results = []

    for q in questions:
        candidates = []

        for temp in temperatures:
            answer, iter_count = generate_with_convergence(
                model, q, device, temperature=temp
            )
            candidates.append({
                "question": q,
                "answer": answer,
                "iter_count": iter_count,
                "temperature": temp,
            })

        candidates.sort(key=lambda x: x["iter_count"], reverse=True)

        best = candidates[0]
        worst = candidates[-1]

        q_short = q[:30] + "..." if len(q) > 30 else q
        best_short = best["answer"][:40] + "..." if len(best["answer"]) > 40 else best["answer"]
        worst_short = worst["answer"][:40] + "..." if len(worst["answer"]) > 40 else worst["answer"]

        print(f"\nQ: {q_short}")
        print(f"  Best:  iter={best['iter_count']:,}  -> {best_short}")
        print(f"  Worst: iter={worst['iter_count']:,} -> {worst_short}")

        results.append({
            "question": q,
            "best": best,
            "worst": worst,
            "all": candidates,
        })

    return results


def compute_self_play_loss(model, results, device):
    """
    best 답변으로 학습
    worst 답변에 패널티
    """
    sep = model.tokenizer.sep_id
    eos = model.tokenizer.eos_id
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    count = 0

    for r in results:
        q = r["question"]
        best_item = r["best"]
        worst_item = r["worst"]
        best = best_item["answer"]
        worst = worst_item["answer"]

        # 수렴 횟수 차이가 충분할 때만 학습
        iter_gap = worst_item["iter_count"] - best_item["iter_count"]
        threshold = best_item["iter_count"] * 0.1
        if iter_gap < threshold:
            print(f"  -> skip (차이 {iter_gap}회, 신호 약함)")
            continue

        def seq_and_target(question: str, answer: str):
            q_ids = model.tokenizer.encode(question)
            a_ids = model.tokenizer.encode(answer)
            full = q_ids + [sep] + a_ids + [eos]
            inp = torch.tensor([full[:-1]], device=device)
            tgt = torch.tensor([full[1:]], device=device)
            tgt[0, : len(q_ids)] = 0
            return inp, tgt

        inp_best, tgt_best = seq_and_target(q, best)
        _, _, _, loss_dict = model(inp_best, tgt_best)
        best_loss = loss_dict["ce_loss"]

        inp_worst, tgt_worst = seq_and_target(q, worst)
        _, _, _, loss_dict_w = model(inp_worst, tgt_worst)
        worst_loss = loss_dict_w["ce_loss"]

        loss = best_loss - 0.3 * worst_loss
        total_loss = total_loss + loss
        count += 1

    return total_loss / max(count, 1)


def run_self_play(
    ckpt_path: str,
    data_path: str,
    rounds: int = 10,
    questions_per_round: int = 20,
    device: str = "cuda",
):
    """Self-Play 메인 루프"""
    from salad.model import SALADModel
    import random

    model = SALADModel()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data[0], dict):
        questions = [d["question"] for d in data]
    else:
        questions = [d[0] for d in data]

    print("Self-Play 시작")
    print(f"총 {rounds} 라운드 x {questions_per_round} 질문")
    print("=" * 50)

    best_avg_iter = float("inf")
    Path("checkpoints").mkdir(exist_ok=True)

    for round_n in range(1, rounds + 1):
        print(f"\n[Round {round_n}/{rounds}]")

        sample_q = random.sample(
            questions,
            min(questions_per_round, len(questions)),
        )

        results = self_play_session(model, sample_q, device)

        avg_iter = sum(r["best"]["iter_count"] for r in results) / len(results)
        print(f"\n평균 수렴 횟수: {avg_iter:,.0f}")

        model.train()
        optimizer.zero_grad()
        loss = compute_self_play_loss(model, results, device)
        loss.backward()
        optimizer.step()

        print(f"Loss: {loss.item():.4f}")

        if avg_iter < best_avg_iter:
            best_avg_iter = avg_iter
            save_path = f"checkpoints/self_play_round{round_n}.pt"
            torch.save({
                "round": round_n,
                "avg_iter": avg_iter,
                "loss": loss.item(),
                "model_state_dict": model.state_dict(),
            }, save_path)
            print(f"개선! 저장: {save_path}")

    print("\nSelf-Play 완료")
    print(f"최종 평균 수렴: {best_avg_iter:,.0f}회")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/stage2_qa_korean_final.pt")
    parser.add_argument("--data", default="data/qa_996.json")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--questions_per_round", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    run_self_play(
        ckpt_path=args.ckpt,
        data_path=args.data,
        rounds=args.rounds,
        questions_per_round=args.questions_per_round,
        device=args.device,
    )
