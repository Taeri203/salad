"""SequenceMemory: 시퀀스 압축 기반 기억 모듈.

현재: 마지막 토큰 선형 압축 (검증용)
# TODO Phase 4: mamba_ssm 패키지로 교체하여 진정한 SSM 기억 구현
"""

import torch
import torch.nn as nn


class SequenceMemory(nn.Module):
    """시퀀스를 고정 크기 state로 압축하여 기억을 유지하는 모듈.

    persistent_state를 통해 추론 시 대화 간 연속성을 제공한다.
    학습 시에만 epsilon 노이즈를 주입하여 정규화 효과를 준다.
    """

    def __init__(self, hidden: int, state_size: int = 64) -> None:
        super().__init__()
        self.hidden = hidden
        self.state_size = state_size
        self.compress = nn.Linear(hidden, hidden)
        self.register_buffer("persistent_state", torch.zeros(1, 1, hidden))

    def forward(
        self, x: torch.Tensor, reset: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """입력에 기억 state를 합성하여 반환.

        Args:
            x: (B, S, H) 입력 텐서
            reset: True이면 persistent_state 초기화

        Returns:
            (x + canvas [+ epsilon], state) 튜플
        """
        if reset:
            self.persistent_state = torch.zeros_like(self.persistent_state)

        new_state = torch.tanh(self.compress(x[:, -1:, :]))  # (B, 1, H)

        self.persistent_state = new_state.mean(dim=0, keepdim=True).detach()

        B, S, H = x.shape
        canvas = new_state.expand(B, S, H)

        if self.training:
            epsilon = torch.randn_like(canvas) * 0.01
            return x + canvas + epsilon, new_state

        return x + canvas, new_state
