"""Training loop for gate-only optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainStats:
    loss: float
    convergence_score: float
    mean_iter: float


def _collate(batch: list[Any]) -> dict[str, torch.Tensor]:
    if not batch or not isinstance(batch[0], dict):
        raise ValueError("Dataset items must be non-empty dictionaries.")
    keys = batch[0].keys()
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        values = [item[k] for item in batch]
        if torch.is_tensor(values[0]):
            out[k] = torch.stack(values)
        else:
            out[k] = torch.tensor(values)
    return out


def _iter_gate_params(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if ".gate." in name:
            params.append(param)
        else:
            param.requires_grad = False
    return params


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def train_gates(
    model: nn.Module,
    dataset: Any,
    epochs: int = 1,
    lr: float = 1e-4,
    convergence_reward: bool = True,
    batch_size: int = 2,
    lm_weight: float = 1.0,
    conv_weight: float = 0.1,
    log_fn: Any = None,
) -> dict[str, float]:
    """Train only convergence gate parameters while base weights stay frozen.

    Loss = lm_weight * LM_loss + conv_weight * convergence_loss

    LM loss teaches gates which iteration patterns preserve output quality.
    Convergence loss regularises toward fewer iterations.
    When ``labels`` are not provided in the dataset the LM loss term is
    computed automatically by shifting ``input_ids`` as targets.

    *log_fn*, if provided, is called with ``(epoch, step, loss_dict)``
    after every optimiser step.
    """
    gate_params = _iter_gate_params(model)
    if not gate_params:
        raise ValueError("No gate parameters found. Call SALADInjector.inject() first.")

    optimizer = torch.optim.AdamW(gate_params, lr=lr)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate,
    )
    device = _model_device(model)

    model.train()
    last = TrainStats(loss=0.0, convergence_score=0.0, mean_iter=0.0)

    for epoch in range(epochs):
        for step, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}

            if "labels" not in batch and "input_ids" in batch:
                batch["labels"] = batch["input_ids"].clone()

            outputs = model(**batch)

            lm_loss = getattr(outputs, "loss", None)
            if lm_loss is None:
                lm_loss = torch.tensor(0.0, device=device)

            conv_loss = getattr(model, "_salad_convergence_loss", None)
            if conv_loss is None or not isinstance(conv_loss, torch.Tensor):
                raise ValueError(
                    "Model does not expose _salad_convergence_loss. "
                    "Ensure SALADInjector.inject() was called."
                )

            loss = lm_weight * lm_loss + conv_weight * conv_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate_params, max_norm=1.0)
            optimizer.step()

            conv_score = float(
                getattr(model, "_salad_last_convergence_score", 0.0)
            )
            mean_iter = float(
                getattr(model, "_salad_last_mean_iter", 1.0)
            )

            last = TrainStats(
                loss=float(loss.detach().item()),
                convergence_score=conv_score,
                mean_iter=mean_iter,
            )

            if log_fn is not None:
                log_fn(epoch, step, {
                    "loss": last.loss,
                    "lm_loss": float(lm_loss.detach().item()),
                    "conv_loss": float(conv_loss.detach().item()),
                    "conv_score": conv_score,
                    "mean_iter": mean_iter,
                })

    return {
        "loss": last.loss,
        "convergence_score": last.convergence_score,
        "mean_iter": last.mean_iter,
    }
