"""Latency benchmark: vanilla vs SALAD-injected model tokens/sec comparison."""

from __future__ import annotations

import time
from typing import Any

import torch

from .reporter import BenchmarkResult


@torch.inference_mode()
def measure_latency(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    warmup_runs: int = 1,
    measure_runs: int = 3,
) -> dict[str, float]:
    """Measure tokens/sec and total latency over multiple runs."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    for _ in range(warmup_runs):
        model.generate(**inputs, max_new_tokens=max_new_tokens)

    elapsed_list: list[float] = []
    tokens_generated_list: list[int] = []

    for _ in range(measure_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        elapsed_list.append(elapsed)
        tokens_generated_list.append(output.shape[1] - input_len)

    avg_elapsed = sum(elapsed_list) / len(elapsed_list)
    avg_tokens = sum(tokens_generated_list) / len(tokens_generated_list)
    tokens_per_sec = avg_tokens / avg_elapsed if avg_elapsed > 0 else 0.0

    return {
        "avg_elapsed_sec": avg_elapsed,
        "avg_tokens_generated": avg_tokens,
        "tokens_per_sec": tokens_per_sec,
    }


def run_latency_comparison(
    model_name: str,
    vanilla_model: Any,
    salad_model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
) -> BenchmarkResult:
    """Run latency comparison and return a BenchmarkResult."""
    vanilla = measure_latency(vanilla_model, tokenizer, prompt, max_new_tokens)
    salad = measure_latency(salad_model, tokenizer, prompt, max_new_tokens)

    overhead = (
        (salad["avg_elapsed_sec"] - vanilla["avg_elapsed_sec"])
        / vanilla["avg_elapsed_sec"]
        * 100
        if vanilla["avg_elapsed_sec"] > 0
        else 0.0
    )

    return BenchmarkResult(
        model_name=model_name,
        benchmark_type="latency",
        metrics={
            "vanilla_tokens_per_sec": vanilla["tokens_per_sec"],
            "salad_tokens_per_sec": salad["tokens_per_sec"],
            "vanilla_elapsed_sec": vanilla["avg_elapsed_sec"],
            "salad_elapsed_sec": salad["avg_elapsed_sec"],
            "overhead_pct": overhead,
        },
    )
