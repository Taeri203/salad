"""Benchmark for SALADInjector.inject() wall-clock time."""

from __future__ import annotations

import time
from typing import Any

import torch.nn as nn

from salad_kit import SALADInjector

from .reporter import BenchmarkResult


def measure_inject_time(
    model: nn.Module,
    convergence_threshold: float = 0.01,
    max_iter: int = 20,
    recursive: bool = False,
    runs: int = 1,
) -> dict[str, float]:
    """Measure inject() wall-clock time. Only first run actually injects."""
    t0 = time.perf_counter()
    model = SALADInjector.inject(
        model,
        convergence_threshold=convergence_threshold,
        max_iter=max_iter,
        recursive=recursive,
    )
    elapsed = time.perf_counter() - t0
    return {"inject_time_sec": elapsed}


def run_inject_time_benchmark(
    model_name: str,
    model: nn.Module,
    **inject_kwargs: Any,
) -> BenchmarkResult:
    metrics = measure_inject_time(model, **inject_kwargs)
    return BenchmarkResult(
        model_name=model_name,
        benchmark_type="inject_time",
        metrics=metrics,
    )
