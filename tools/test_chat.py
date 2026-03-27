"""chat.py 자동 테스트: 5개 질문 + refine_rounds 비교."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import torch
from salad.model import SALADModel

CKPT = "checkpoints/phase25_ep800.pt"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SALADModel()
    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    epoch = ckpt.get("epoch", "?")
    loss = ckpt.get("loss", 0)
    print(f"SALAD v3.0 | epoch: {epoch} | loss: {loss:.4f} | device: {device}")
    print("=" * 70)

    questions = [
        ("파이썬에서 리스트를 역순으로 정렬하려면?", True),
        ("TCP와 UDP의 차이는?", True),
        ("객체지향 프로그래밍의 4대 원칙은?", True),
        ("안녕하세요", False),
        ("1 더하기 1은?", False),
    ]

    # --- refine_rounds=1 ---
    print("\n[refine_rounds=1]")
    for q, in_data in questions:
        tag = "학습O" if in_data else "학습X"
        resp, iters = model.generate(q, device=device, refine_rounds=1)
        print(f"\n  [{tag}] Q: {q}")
        print(f"         A: {resp}")
        print(f"         (순환 {iters}회)")

    # --- refine_rounds=3 ---
    print("\n" + "=" * 70)
    print("[refine_rounds=3]")
    for q, in_data in questions:
        tag = "학습O" if in_data else "학습X"
        resp, iters = model.generate(q, device=device, refine_rounds=3)
        print(f"\n  [{tag}] Q: {q}")
        print(f"         A: {resp}")
        print(f"         (순환 {iters}회)")

    print("\n" + "=" * 70)
    print("테스트 완료")


if __name__ == "__main__":
    main()
