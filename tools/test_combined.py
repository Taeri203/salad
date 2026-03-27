"""통합학습 테스트: 커리큘럼 + QA 동시 확인."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")

import torch
import argparse
from salad.model import SALADModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/phase25_ep200.pt")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model = SALADModel()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    epoch = ckpt.get("epoch", "?")
    loss = ckpt.get("loss", 0)
    print(f"SALAD v3.0 | ckpt: {args.ckpt} | epoch: {epoch} | loss: {loss:.4f}")
    print("=" * 70)

    tests = [
        ("Stage1", "ㄱ은 무슨 글자야?", "기역입니다."),
        ("Stage1", "ㅎ은 무슨 글자야?", "히읗입니다."),
        ("Stage2", "ㄱ과 ㅏ를 합치면?", "가입니다."),
        ("Stage2", "ㄴ과 ㅗ를 합치면?", "노입니다."),
        ("Stage3", "가에 받침 ㄱ을 붙이면?", "각입니다."),
        ("Stage4", "가방이 뭐야?", "물건을 넣어 들고 다니는 것입니다."),
        ("Stage6", "안녕하세요", "안녕하세요! 반갑습니다."),
        ("Stage6", "이름이 뭐예요?", "저는 SALAD입니다."),
        ("QA", "객체지향 프로그래밍의 4대 원칙은?", "캡슐화, 상속, 다형성, 추상화입니다."),
        ("QA", "TCP와 UDP의 차이는?", "(긴 답변)"),
        ("QA", "파이썬에서 리스트를 역순으로 정렬하려면?", "sort(reverse=True)..."),
    ]

    correct = 0
    total = len(tests)

    for tag, q, expected in tests:
        resp, iters = model.generate(q, device=device)
        match = "O" if resp.strip() == expected.strip() else ""
        if match:
            correct += 1
        print(f"\n[{tag}] Q: {q}")
        print(f"  정답: {expected}")
        print(f"  응답: {resp} {match}")
        print(f"  (순환 {iters}회)")

    print(f"\n{'=' * 70}")
    print(f"정확도: {correct}/{total}")
    print("테스트 완료")


if __name__ == "__main__":
    main()
