"""Example: Visualize convergence statistics after SALAD injection.

Usage::

    python examples/visualize_convergence.py --model Qwen/Qwen2.5-0.5B

Requires ``matplotlib`` (included in ``pip install -e ".[full]"``).
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector
from salad_kit.visualization import (
    collect_convergence_stats,
    plot_convergence_heatmap,
    plot_delta_curve,
    plot_layer_iterations,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize SALAD convergence")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--prompt", default="What is deep learning?")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    from pathlib import Path

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, trust_remote_code=True,
    )

    model = SALADInjector.inject(model, recursive=False)
    print("SALAD injected.")

    inputs = tokenizer(args.prompt, return_tensors="pt")
    stats_over_passes: list[dict] = []

    for i in range(3):
        with torch.no_grad():
            model(**inputs)
        stats = collect_convergence_stats(model)
        stats_over_passes.append(stats)
        print(f"  Pass {i+1}: mean_iter={stats['mean_iter']:.1f}, mean_delta={stats['mean_delta']:.6f}")

    last_stats = stats_over_passes[-1]
    plot_layer_iterations(last_stats, save_path=out / "layer_iterations.png")
    plot_delta_curve(last_stats, save_path=out / "delta_curve.png")
    plot_convergence_heatmap(stats_over_passes, save_path=out / "convergence_heatmap.png")
    print(f"\nCharts saved to {out}/")


if __name__ == "__main__":
    main()
