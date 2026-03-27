"""FlowMatchingHead: 기억 state 기반 Flow Matching 출력 헤드.

핵심 원리:
- x0 = SequenceMemory state로 채워진 초안 (기억 덩어리)
- x1 = 정답 텍스트 임베딩 (학습 시 detach)
- 직선 경로 학습으로 1~2 step 수렴 가능
- 기존 Diffusion의 N(0,I) 전제 없이, 정보 있는 시작점에서 출발
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatchingHead(nn.Module):
    """Flow Matching 기반 출력 생성 헤드.

    Rectified Flow의 직선 경로를 학습하여,
    기억 state에서 출발해 타겟 임베딩 방향으로 이동한다.
    """

    def __init__(self, hidden: int, vocab_size: int, steps: int = 10) -> None:
        super().__init__()
        self.steps = steps
        self.hidden = hidden

        self.vector_field = nn.Sequential(
            nn.Linear(hidden + 1, hidden * 2),
            nn.GELU(),
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
        )

        self.out_proj = nn.Linear(hidden, vocab_size)

    def forward(self, x0: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """Euler 적분으로 x0에서 출발하여 logits 생성.

        Args:
            x0: (B, S, H) 시작점 텐서
            steps: ODE step 수 (None이면 self.steps 사용)

        Returns:
            (B, S, vocab_size) logits
        """
        steps = steps or self.steps
        x_t = x0.clone()

        for i in range(steps):
            t = torch.full(
                (*x_t.shape[:2], 1),
                i / steps,
                device=x_t.device,
                dtype=x_t.dtype,
            )
            v = self.vector_field(torch.cat([x_t, t], dim=-1))
            x_t = x_t + v / steps

        return self.out_proj(x_t)

    def compute_loss(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """직선 경로 Flow Matching 손실 계산.

        Args:
            x0: (B, S, H) 시작점 (memory output)
            x1: (B, S, H) 타겟 (정답 임베딩, detached)

        Returns:
            MSE loss scalar
        """
        t = torch.rand(*x0.shape[:2], 1, device=x0.device, dtype=x0.dtype)
        x_t = (1 - t) * x0 + t * x1
        target = x1 - x0
        pred = self.vector_field(torch.cat([x_t, t], dim=-1))
        return F.mse_loss(pred, target)
