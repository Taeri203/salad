"""VRAM/memory benchmark for vanilla vs SALAD-injected models."""

from __future__ import annotations

import gc
from typing import Any

import torch

from .reporter import BenchmarkResult


def _get_peak_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def _reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()


@torch.inference_mode()
def measure_memory(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    """Measure peak VRAM usage during a single generate call."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    _reset_peak_memory()
    model.generate(**inputs, max_new_tokens=max_new_tokens)
    peak_mb = _get_peak_memory_mb()

    return {"peak_vram_mb": peak_mb}


def run_memory_comparison(
    model_name: str,
    vanilla_model: Any,
    salad_model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
) -> BenchmarkResult:
    """Run VRAM comparison and return a BenchmarkResult."""
    vanilla = measure_memory(vanilla_model, tokenizer, prompt, max_new_tokens)
    salad = measure_memory(salad_model, tokenizer, prompt, max_new_tokens)

    overhead = (
        (salad["peak_vram_mb"] - vanilla["peak_vram_mb"])
        / vanilla["peak_vram_mb"]
        * 100
        if vanilla["peak_vram_mb"] > 0
        else 0.0
    )

    return BenchmarkResult(
        model_name=model_name,
        benchmark_type="memory",
        metrics={
            "vanilla_peak_vram_mb": vanilla["peak_vram_mb"],
            "salad_peak_vram_mb": salad["peak_vram_mb"],
            "overhead_pct": overhead,
        },
    )
