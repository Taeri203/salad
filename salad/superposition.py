"""SuperpositionZone: 수렴 기반 동적 순환 어텐션 레이어."""

import torch
import torch.nn as nn

from .gate import ConvergenceGate


class SuperpositionZone(nn.Module):
    """양방향/단방향 어텐션을 수렴까지 반복하는 동적 레이어.

    벡터 변화량이 threshold 이하로 떨어지면 조기 탈출한다.
    causal=True이면 causal mask를 적용하여 자기회귀 생성에 적합하게 동작한다.
    """

    def __init__(
        self,
        hidden: int,
        heads: int,
        max_iter: int = 20,
        threshold: float = 0.01,
        dropout: float = 0.1,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.max_iter = max_iter
        self.causal = causal
        self.gate = ConvergenceGate(threshold)

        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.Dropout(dropout),
        )

    def _get_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """상삼각 causal mask 생성 (-inf로 미래 위치 차단)."""
        return torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, int, list[float], torch.Tensor]:
        """수렴까지 반복 후 (output, 반복횟수, delta_history, last_delta_tensor) 반환."""
        _, S, _ = x.shape
        attn_mask = self._get_causal_mask(S, x.device) if self.causal else None

        history: list[float] = []
        previous = x
        last_delta_tensor: torch.Tensor | None = None

        for i in range(self.max_iter):
            normed = self.norm1(x)
            attn_out, _ = self.attn(normed, normed, normed, attn_mask=attn_mask)
            x = x + attn_out

            normed = self.norm2(x)
            x = x + self.ffn(normed)

            converged, delta_val, delta_tensor = self.gate(x, previous)
            history.append(delta_val)
            last_delta_tensor = delta_tensor

            if converged:
                return x, i + 1, history, last_delta_tensor

            previous = x

        return x, self.max_iter, history, last_delta_tensor
