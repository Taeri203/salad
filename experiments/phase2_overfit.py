"""Phase 2 과적합 테스트: 100쌍 QA로 300 epoch 학습, loss 50%+ 감소 검증."""

import sys
import os
import argparse

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from salad import SALADModel, SALADTokenizer
from training import Trainer


def generate_qa_pairs() -> list[tuple[str, str]]:
    """100쌍 검증용 QA 데이터 생성."""
    pairs: list[tuple[str, str]] = []

    simple_qa = [
        ("안녕하세요", "반갑습니다"),
        ("감사합니다", "천만에요"),
        ("이름이 뭐예요", "저는 샐러드입니다"),
        ("오늘 날씨 어때", "화창하고 좋습니다"),
        ("몇 시예요", "지금은 세시입니다"),
        ("뭐 먹을까", "김치찌개 어떨까요"),
        ("어디 가요", "학교에 갑니다"),
        ("잘 자요", "좋은 꿈 꾸세요"),
        ("좋아하는 색", "파란색을 좋아해요"),
        ("취미가 뭐예요", "독서를 좋아합니다"),
    ]
    pairs.extend(simple_qa)

    for i in range(30):
        pairs.append((f"숫자 {i}는 무엇", f"답은 {i}입니다"))

    words = [
        "사과", "바나나", "포도", "딸기", "수박",
        "고양이", "강아지", "토끼", "새", "물고기",
        "빨강", "파랑", "노랑", "초록", "보라",
        "봄", "여름", "가을", "겨울", "날씨",
    ]
    for w in words:
        pairs.append((f"{w}을 설명해줘", f"{w}은 좋은 것입니다"))

    greetings = [
        ("좋은 아침", "좋은 아침이에요"),
        ("좋은 점심", "맛있게 드세요"),
        ("좋은 저녁", "편안한 저녁이에요"),
        ("수고했어요", "당신도 수고했어요"),
        ("힘내세요", "응원하고 있어요"),
    ]
    pairs.extend(greetings)

    for i in range(35):
        q = f"테스트 질문 {i}번"
        a = f"테스트 답변 {i}번"
        pairs.append((q, a))

    return pairs[:100]


def run_checklist(device: str) -> None:
    """구현 완료 5-point 체크리스트."""
    print("=" * 60)
    print("구현 완료 체크리스트 (5-point)")
    print("=" * 60)

    # 1. 토크나이저 왕복
    tok = SALADTokenizer()
    assert tok.decode(tok.encode("안녕하세요")) == "안녕하세요"
    print("  [1/5] PASS - 토크나이저 왕복 무손실")

    # 2. 모델 forward shape
    model = SALADModel(hidden=256, heads=8, num_layers=4).to(device)
    ids = torch.randint(0, tok.vocab_size, (2, 20), device=device)
    out, n = model(ids)
    assert out.shape == (2, 20, tok.vocab_size), f"Shape 불일치: {out.shape}"
    print(f"  [2/5] PASS - forward shape {tuple(out.shape)} (vocab={tok.vocab_size})")

    # 3. eval 시 결정성
    model.eval()
    test_ids = torch.randint(0, tok.vocab_size, (2, 20), device=device)
    with torch.no_grad():
        a = model(test_ids)[0]
        b = model(test_ids)[0]
    assert torch.allclose(a, b), "eval 모드에서 출력이 다릅니다!"
    print("  [3/5] PASS - eval 시 결정적 출력")

    # 4. loss 계산
    model.train()
    target_ids = torch.randint(1, tok.vocab_size, (2, 20), device=device)
    logits, n_iters, loss, loss_dict = model(ids, target_ids)
    assert not torch.isnan(loss), "Loss가 NaN입니다!"
    print(f"  [4/5] PASS - loss={loss.item():.4f} (CE={loss_dict['ce_loss'].item():.4f}, FM={loss_dict['fm_loss'].item():.4f})")

    # 5. 학습 가능
    loss.backward()
    assert model.embedding.weight.grad is not None, "Gradient가 흐르지 않습니다!"
    grad_norm = model.embedding.weight.grad.norm().item()
    print(f"  [5/5] PASS - gradient 정상 (embedding grad norm={grad_norm:.6f})")

    print(f"\n  모델 파라미터: {model.param_count()}")
    print("  >>> 5-point 체크리스트 전체 PASS!")
    print("=" * 60)

    del model
    torch.cuda.empty_cache() if device == "cuda" else None


def run_overfit_test(device: str, epochs: int = 300, batch_size: int = 32) -> None:
    """100쌍 과적합 테스트."""
    print("\n" + "=" * 60)
    print(f"Phase 2 과적합 테스트 ({epochs} epochs, batch={batch_size})")
    print("=" * 60)

    qa_pairs = generate_qa_pairs()
    print(f"  QA 데이터: {len(qa_pairs)}쌍")

    model = SALADModel(hidden=256, heads=8, num_layers=4, max_iter=5, threshold=0.005)
    print(f"  모델 파라미터: {model.param_count()}")

    trainer = Trainer(model, device=device, lr=3e-4)
    results = trainer.train(qa_pairs, epochs=epochs, batch_size=batch_size, max_len=64)

    initial_loss = results["train_losses"][0]
    final_loss = results["train_losses"][-1]
    reduction = (initial_loss - final_loss) / initial_loss * 100

    print(f"\n  초기 Loss: {initial_loss:.4f}")
    print(f"  최종 Loss: {final_loss:.4f}")
    print(f"  감소율:    {reduction:.1f}%")

    if reduction >= 50:
        print("  >>> PASS - Loss 50% 이상 감소!")
    else:
        print("  >>> WARN - Loss 감소 부족. 하이퍼파라미터 조정 필요.")

    # 학습 곡선 저장
    plt.figure(figsize=(10, 5))
    plt.plot(results["train_losses"], label="Train Loss", linewidth=1)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SALAD v3.0 Phase 2 Overfit Test")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs("checkpoints", exist_ok=True)
    plot_path = os.path.join("checkpoints", "phase2_loss_curve.png")
    plt.savefig(plot_path, dpi=150)
    print(f"  학습 곡선 저장: {plot_path}")

    ckpt_path = os.path.join("checkpoints", "phase2_overfit.pt")
    trainer.save_checkpoint(ckpt_path, epoch=epochs, loss=final_loss)
    print(f"  체크포인트 저장: {ckpt_path}")

    # 샘플 추론
    print("\n  [샘플 추론]")
    model.eval()
    samples = ["안녕하세요", "숫자 5는 무엇", "오늘 날씨 어때"]
    for q in samples:
        answer, n_iters = model.generate(q, device=device)
        print(f"    Q: {q}")
        print(f"    A: {answer} (반복: {n_iters}회)")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SALAD Phase 2 Overfit Test")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 사용 불가, CPU로 전환")
        args.device = "cpu"

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    run_checklist(args.device)
    run_overfit_test(args.device, args.epochs, args.batch_size)
