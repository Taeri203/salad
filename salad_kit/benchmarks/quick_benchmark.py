"""Quick latency/iteration benchmark for injected models."""

from __future__ import annotations

import time
from typing import Any

import torch


@torch.inference_mode()
def run_quick_benchmark(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    t0 = time.perf_counter()
    _ = model.generate(**inputs, max_new_tokens=max_new_tokens)
    elapsed = time.perf_counter() - t0

    return {
        "elapsed_sec": elapsed,
        "mean_iter": float(getattr(model, "_salad_last_mean_iter", 0.0)),
        "convergence_score": float(getattr(model, "_salad_last_convergence_score", 0.0)),
    }
