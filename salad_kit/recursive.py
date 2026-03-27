"""Recursive inference wrapper for iterative self-refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class RecursiveConfig:
    enabled: bool = True
    max_recursion: int = 10
    min_improvement: float = 1e-4
    patience: int = 2


class RecursiveWrapper:
    """Wrap model.generate with recursive prompting.

    After each generate() call, the convergence score is compared to the
    previous best.  If it doesn't improve by at least ``min_improvement``
    for ``patience`` consecutive rounds, recursion stops early.
    """

    def __init__(self, model: Any, config: RecursiveConfig) -> None:
        self.model = model
        self.config = config
        self._base_generate = model.generate

    def patch(self) -> None:
        if getattr(self.model, "_salad_recursive_patched", False):
            return

        base_gen = self._base_generate
        cfg = self.config
        model_ref = self.model

        def _generate_with_recursion(*args: Any, **kwargs: Any) -> torch.Tensor:
            if not cfg.enabled:
                return base_gen(*args, **kwargs)

            input_ids = kwargs.pop("input_ids", None)
            if input_ids is None and len(args) > 0:
                input_ids = args[0]
                args = args[1:]

            if input_ids is None:
                return base_gen(*args, **kwargs)

            current_input = input_ids
            best_score = float("inf")
            stall_count = 0
            last_output: torch.Tensor | None = None

            for _ in range(cfg.max_recursion):
                output = base_gen(*args, input_ids=current_input, **kwargs)
                last_output = output

                score = float(getattr(model_ref, "_salad_last_convergence_score", 0.0))
                if score + cfg.min_improvement < best_score:
                    best_score = score
                    stall_count = 0
                else:
                    stall_count += 1
                    if stall_count >= cfg.patience:
                        break

                if not hasattr(output, "shape") or output.ndim < 2:
                    break
                if output.shape[1] <= current_input.shape[1]:
                    break
                current_input = output

            if last_output is None:
                raise RuntimeError("Recursive generation did not produce output.")
            return last_output

        self.model.generate = _generate_with_recursion  # type: ignore[method-assign]
        self.model._salad_recursive_patched = True  # type: ignore[attr-defined]
