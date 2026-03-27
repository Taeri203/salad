"""커리큘럼 학습 단계별 테스트."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import torch
from salad.model import SALADModel

CKPT = "checkpoints/phase25_best.pt"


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
        ("Stage 1", "ㄱ은 무슨 글자야?", "기역입니다."),
        ("Stage 1", "ㅏ은 무슨 소리야?", "아 소리입니다."),
        ("Stage 1", "ㅎ은 무슨 글자야?", "히읗입니다."),
        ("Stage 1", "ㅣ은 무슨 소리야?", "이 소리입니다."),
        ("이전학습", "객체지향 프로그래밍의 4대 원칙은?", "캡슐화, 상속, 다형성, 추상화입니다."),
        ("이전학습", "파이썬에서 리스트를 역순으로 정렬하려면?", "sort(reverse=True)..."),
    ]

    for tag, q, expected in questions:
        resp, iters = model.generate(q, device=device)
        match = "✓" if resp.strip() == expected.strip() else ""
        print(f"\n[{tag}] Q: {q}")
        print(f"  정답: {expected}")
        print(f"  응답: {resp} {match}")
        print(f"  (순환 {iters}회)")

    print("\n" + "=" * 70)
    print("테스트 완료")


if __name__ == "__main__":
    main()
