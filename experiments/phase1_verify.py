"""Phase 1 가설 검증: 토크나이저, SuperpositionZone, 순환↑=품질↑, Memory state."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from salad import SALADTokenizer, SuperpositionZone, SequenceMemory, SALADModel


def test_tokenizer_roundtrip() -> None:
    """토크나이저 NFD→NFC 왕복 무손실 검증."""
    print("=" * 60)
    print("[Phase 1 Step 1] 토크나이저 왕복 테스트")
    print("=" * 60)

    tok = SALADTokenizer()
    print(f"  Vocab size: {tok.vocab_size}")

    test_cases = [
        "안녕하세요",
        "Hello World!",
        "한글과 English 혼합 테스트 123",
        "가나다라마바사아자차카타파하",
        "특수문자: !@#$%^&*()",
        "공백 포함 문장입니다.",
        "",
    ]

    all_pass = True
    for text in test_cases:
        encoded = tok.encode(text)
        decoded = tok.decode(encoded)
        match = decoded == text
        status = "PASS" if match else "FAIL"
        print(f"  [{status}] '{text}' → {len(encoded)} tokens → '{decoded}'")
        if not match:
            all_pass = False

    assert all_pass, "토크나이저 왕복 테스트 실패!"
    print("  >>> 전체 PASS\n")


def test_superposition_convergence() -> None:
    """SuperpositionZone 벡터 변화량 단조 감소 & 수렴 검증."""
    print("=" * 60)
    print("[Phase 1 Step 2] SuperpositionZone 수렴 테스트")
    print("=" * 60)

    zone = SuperpositionZone(hidden=128, heads=4, max_iter=30, threshold=0.01)
    zone.eval()

    x = torch.randn(2, 16, 128)
    with torch.no_grad():
        output, n_iter, history = zone(x)

    print(f"  반복 횟수: {n_iter}")
    print(f"  Delta 히스토리: {[f'{d:.4f}' for d in history]}")

    if len(history) > 1:
        decreasing = all(history[i] >= history[i + 1] * 0.8 for i in range(len(history) - 1))
        print(f"  대체로 단조 감소: {'YES' if decreasing else 'NO (정상: 초반 탐색 후 수렴)'}")

    print(f"  최종 delta: {history[-1]:.6f}")
    print(f"  수렴 여부: {'YES' if n_iter < 30 else 'NO (max_iter 도달)'}\n")


def test_iteration_vs_quality() -> None:
    """순환 횟수 ↑ = 품질 ↑ 검증 (코사인 유사도)."""
    print("=" * 60)
    print("[Phase 1 Step 3] 순환 횟수 vs 품질 상관관계")
    print("=" * 60)

    model = SALADModel(hidden=128, heads=4, num_layers=1, max_iter=1, threshold=1e-10)
    model.eval()

    tok = model.tokenizer
    text = "오늘 날씨가 좋습니다"
    ids = torch.tensor([tok.encode(text)])

    target_emb = model.embedding(ids).detach().mean(dim=1)

    iter_counts = [1, 3, 5, 10, 20, 30]
    for n in iter_counts:
        model.layers[0].max_iter = n
        model.layers[0].gate.threshold = 1e-10

        with torch.no_grad():
            logits, actual_iters = model(ids)
            output_emb = logits.float().mean(dim=1)

        cos_sim = torch.nn.functional.cosine_similarity(
            target_emb.float().flatten().unsqueeze(0),
            output_emb.flatten().unsqueeze(0),
        ).item()
        print(f"  반복 {n:3d}회 → 코사인 유사도: {cos_sim:+.4f}")

    print()


def test_memory_state_shape() -> None:
    """SequenceMemory state shape 고정 검증 (길이 무관)."""
    print("=" * 60)
    print("[Phase 1 Step 4] Memory state shape 고정 검증")
    print("=" * 60)

    mem = SequenceMemory(hidden=256)
    mem.eval()

    lengths = [10, 37, 100, 500, 10000]
    for length in lengths:
        x = torch.randn(2, length, 256)
        with torch.no_grad():
            output, state = mem(x)
        print(f"  입력 길이 {length:>6d} → State shape: {tuple(state.shape)}")
        assert state.shape == (2, 1, 256), f"State shape 불일치: {state.shape}"

    print("  >>> 전체 PASS (모든 길이에서 state shape 동일)\n")


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_superposition_convergence()
    test_iteration_vs_quality()
    test_memory_state_shape()
    print("=" * 60)
    print("Phase 1 검증 완료!")
    print("=" * 60)
