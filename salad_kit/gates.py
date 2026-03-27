"""Convergence gate primitives for iterative layer refinement."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ConvergenceGateConfig:
    """Configuration for the convergence gate."""

    threshold: float = 0.01
    max_iter: int = 20
    eps: float = 1e-8
    trainable_threshold: bool = True
    trainable_scale: bool = True


@dataclass
class GateDecision:
    """Output metadata from a gate evaluation."""

    converged: bool
    delta: torch.Tensor
    scaled_delta: torch.Tensor


class ConvergenceGate(nn.Module):
    """Differentiable convergence gate.

    delta = ||x_t - x_{t-1}|| / (||x_t|| + eps)
    converged if scaled_delta < threshold

    Norm computations use fp32 for numerical stability.  When the inputs
    are already fp32 the caller should avoid redundant casting.
    """

    def __init__(self, config: ConvergenceGateConfig | None = None) -> None:
        super().__init__()
        cfg = config or ConvergenceGateConfig()
        self.config = cfg
        self._eps = cfg.eps

        self.threshold = nn.Parameter(
            torch.tensor(float(cfg.threshold), dtype=torch.float32),
            requires_grad=cfg.trainable_threshold,
        )
        self.scale = nn.Parameter(
            torch.tensor(1.0, dtype=torch.float32),
            requires_grad=cfg.trainable_scale,
        )

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor,
        *,
        check_convergence: bool = True,
    ) -> GateDecision:
        """Compute convergence decision while preserving gradients.

        When *check_convergence* is False the expensive ``.item()`` calls
        (which force a CUDA synchronisation) are skipped and ``converged``
        is always set to True.  Use this for monitoring-only mode
        (max_iter=1) to avoid the ~10x throughput penalty.
        """
        diff_norm = torch.norm(current - previous, dim=-1)
        cur_norm = torch.norm(current, dim=-1).clamp_min(self._eps)
        delta = (diff_norm / cur_norm).mean()

        scale_pos = torch.relu(self.scale)
        threshold_pos = torch.relu(self.threshold)
        scaled_delta = scale_pos * delta

        if check_convergence:
            converged = bool(
                scaled_delta.detach().item() < threshold_pos.detach().item()
            )
        else:
            converged = True

        return GateDecision(
            converged=converged, delta=delta, scaled_delta=scaled_delta,
        )
