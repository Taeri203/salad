"""ConvergenceGate: SuperpositionZone 수렴 판정 모듈."""

import torch
import torch.nn as nn


class ConvergenceGate(nn.Module):
    """벡터 변화량 기반 수렴 판정기.

    delta = ||current - previous||_2 의 배치 평균이
    threshold 미만이면 수렴으로 판정한다.
    """

    def __init__(self, threshold: float = 0.1) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(
        self, current: torch.Tensor, previous: torch.Tensor
    ) -> tuple[bool, float, torch.Tensor]:
        """수렴 여부, delta 스칼라, delta 텐서(grad 유지)를 반환."""
        delta_tensor = torch.norm(current - previous, dim=-1).mean()
        delta_val = delta_tensor.item()
        converged = delta_val < self.threshold
        return converged, delta_val, delta_tensor


class AdaptiveConvergenceGate(ConvergenceGate):
    """학습 가능한 동적 threshold 예측기 (Phase 3 RL용).

    입력 임베딩의 평균을 기반으로 질문 난이도에 따른
    threshold를 동적으로 예측한다.
    # TODO: Phase 3 강화학습에서 reward signal로 threshold 최적화
    """

    def __init__(self, hidden: int, threshold: float = 0.01) -> None:
        super().__init__(threshold)
        self.threshold_predictor = nn.Sequential(
            nn.Linear(hidden, hidden // 4),
            nn.ReLU(),
            nn.Linear(hidden // 4, 1),
            nn.Sigmoid(),
        )
        self.min_threshold = 0.001
        self.max_threshold = 0.05

    def predict_threshold(self, x: torch.Tensor) -> float:
        """입력 임베딩으로부터 동적 threshold를 예측."""
        pooled = x.mean(dim=(0, 1))
        raw = self.threshold_predictor(pooled)
        scaled = self.min_threshold + raw * (self.max_threshold - self.min_threshold)
        return scaled.item()

    def forward(
        self, current: torch.Tensor, previous: torch.Tensor
    ) -> tuple[bool, float]:
        """동적 threshold 기반 수렴 판정."""
        delta = torch.norm(current - previous, dim=-1).mean().item()
        adaptive_threshold = self.predict_threshold(current)
        converged = delta < adaptive_threshold
        return converged, delta
