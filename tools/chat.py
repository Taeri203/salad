"""SALAD v3.0 대화 테스트 CLI."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import torch
from salad.model import SALADModel


def chat(ckpt_path: str, device: str = "cuda") -> None:
    model = SALADModel()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    epoch = ckpt.get("epoch", "?")
    loss = ckpt.get("loss", 0)

    print(f"\nSALAD v3.0 대화 테스트")
    print(f"체크포인트: {ckpt_path}")
    print(f"epoch: {epoch} | loss: {loss:.4f}" if isinstance(loss, float) else f"epoch: {epoch}")
    print(f"params: {model.param_count()}")
    print(f"종료: 'q' 또는 'quit'")
    print("─" * 40)

    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("q", "quit", "exit"):
            print("종료합니다.")
            break

        with torch.no_grad():
            response, n_iters = model.generate(user_input, device=device)

        print(f"SALAD > {response}")
        print(f"       (순환 {n_iters}회)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SALAD v3.0 Chat CLI")
    parser.add_argument("--ckpt", default="checkpoints/phase25_best.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    chat(args.ckpt, args.device)
