"""Convergence-Guided Self-Play for SALAD Kit.

Uses convergence iteration counts as a quality signal: candidates that
converge in fewer iterations are treated as "better".  A contrastive loss
encourages the model to produce outputs that converge faster.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class SelfPlayConfig:
    """Configuration for Self-Play training rounds."""

    temperatures: list[float] = field(default_factory=lambda: [0.5, 0.7, 0.9, 1.1, 1.3])
    n_candidates: int = 5
    iter_gap_threshold_ratio: float = 0.10
    worst_weight: float = 0.3
    lr: float = 1e-5
    rounds: int = 10
    questions_per_round: int = 20
    max_new_tokens: int = 64


@dataclass
class _Candidate:
    text: str
    iter_count: float
    temperature: float


class SelfPlayTrainer:
    """Convergence-guided self-play trainer for HuggingFace CausalLMs.

    Requires a model that has been patched with ``SALADInjector.inject()``
    so that ``model._salad_last_mean_iter`` is available after each forward.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: SelfPlayConfig | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or SelfPlayConfig()
        self._device = self._infer_device()

    def _infer_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def generate_with_convergence(
        self,
        prompt: str,
        temperature: float = 1.0,
    ) -> tuple[str, float]:
        """Generate a response and return ``(decoded_text, mean_iter_count)``."""
        self.model.eval()
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._device)

        with torch.no_grad():
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": temperature > 0,
            }
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            output_ids = self.model.generate(**gen_kwargs)

        mean_iter = float(getattr(self.model, "_salad_last_mean_iter", 1.0))
        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return decoded, mean_iter

    def self_play_round(
        self,
        questions: list[str],
    ) -> list[dict[str, Any]]:
        """Run one self-play round over *questions*.

        For each question, generate ``n_candidates`` answers at different
        temperatures and rank them by convergence iteration count (higher =
        more refined = "best").
        """
        cfg = self.config
        temps = cfg.temperatures[: cfg.n_candidates]
        results: list[dict[str, Any]] = []

        for q in questions:
            candidates: list[_Candidate] = []
            for temp in temps:
                text, iters = self.generate_with_convergence(q, temperature=temp)
                candidates.append(_Candidate(text=text, iter_count=iters, temperature=temp))

            candidates.sort(key=lambda c: c.iter_count, reverse=True)
            best = candidates[0]
            worst = candidates[-1]
            results.append({
                "question": q,
                "best": best,
                "worst": worst,
                "all": candidates,
            })

        return results

    def train_step(
        self,
        results: list[dict[str, Any]],
    ) -> torch.Tensor:
        """Compute contrastive self-play loss: ``best_loss - w * worst_loss``.

        Only pairs with a sufficient iteration gap are included.
        """
        cfg = self.config
        device = self._device
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        count = 0

        for r in results:
            best: _Candidate = r["best"]
            worst: _Candidate = r["worst"]

            gap = best.iter_count - worst.iter_count
            threshold = best.iter_count * cfg.iter_gap_threshold_ratio
            if gap < threshold:
                continue

            q = r["question"]
            best_ids = self.tokenizer(
                q + self.tokenizer.eos_token + best.text,
                return_tensors="pt",
            )["input_ids"].to(device)
            worst_ids = self.tokenizer(
                q + self.tokenizer.eos_token + worst.text,
                return_tensors="pt",
            )["input_ids"].to(device)

            self.model.train()
            best_out = self.model(input_ids=best_ids, labels=best_ids)
            has_best = hasattr(best_out, "loss") and best_out.loss is not None
            best_loss = best_out.loss if has_best else torch.tensor(0.0, device=device)

            worst_out = self.model(input_ids=worst_ids, labels=worst_ids)
            has_worst = hasattr(worst_out, "loss") and worst_out.loss is not None
            worst_loss = worst_out.loss if has_worst else torch.tensor(0.0, device=device)

            loss = best_loss - cfg.worst_weight * worst_loss
            total_loss = total_loss + loss
            count += 1

        return total_loss / max(count, 1)


def run_self_play(
    model: nn.Module,
    tokenizer: Any,
    questions: list[str],
    config: SelfPlayConfig | None = None,
) -> dict[str, Any]:
    """High-level self-play training loop.

    Returns a summary dict with per-round stats.
    """
    cfg = config or SelfPlayConfig()
    trainer = SelfPlayTrainer(model, tokenizer, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    history: list[dict[str, float]] = []
    best_avg_iter = float("inf")

    for round_n in range(1, cfg.rounds + 1):
        sample = random.sample(questions, min(cfg.questions_per_round, len(questions)))
        results = trainer.self_play_round(sample)

        avg_iter = sum(r["best"].iter_count for r in results) / max(len(results), 1)

        model.train()
        optimizer.zero_grad()
        loss = trainer.train_step(results)
        if loss.requires_grad:
            loss.backward()
            optimizer.step()

        loss_val = float(loss.detach().item())
        history.append({"round": round_n, "avg_iter": avg_iter, "loss": loss_val})

        if avg_iter < best_avg_iter:
            best_avg_iter = avg_iter

    return {
        "history": history,
        "best_avg_iter": best_avg_iter,
        "rounds": cfg.rounds,
    }
