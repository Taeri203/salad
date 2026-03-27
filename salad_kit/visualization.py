"""Convergence visualization utilities for SALAD Kit.

Provides helpers to collect per-layer convergence statistics and render
them as heatmaps, bar charts, and delta curves using matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn


def collect_convergence_stats(model: nn.Module) -> dict[str, Any]:
    """Collect per-layer iteration counts and delta values.

    The model must have been patched with ``SALADInjector.inject()`` and
    have run at least one forward pass so that ``_salad_last_iter`` and
    ``_salad_last_delta`` are populated.

    Returns::

        {
            "layers": [0, 1, 2, ...],
            "iterations": [3, 1, 5, ...],
            "deltas": [0.012, 0.002, 0.03, ...],
            "mean_iter": 3.0,
            "mean_delta": 0.015,
        }
    """
    from .detector import ModelDetector

    spec = getattr(model, "_salad_spec", None)
    if spec is None:
        raise ValueError("Model has not been injected with SALADInjector.")

    layers = ModelDetector.get_layers(model, spec)
    iterations: list[int] = []
    deltas: list[float] = []

    for layer in layers:
        iterations.append(int(getattr(layer, "_salad_last_iter", 1)))
        dt = getattr(layer, "_salad_delta_tensor", None)
        deltas.append(float(dt.detach().item()) if dt is not None else 0.0)

    n = max(len(iterations), 1)
    return {
        "layers": list(range(len(iterations))),
        "iterations": iterations,
        "deltas": deltas,
        "mean_iter": sum(iterations) / n,
        "mean_delta": sum(deltas) / n,
    }


def plot_layer_iterations(
    stats: dict[str, Any],
    save_path: str | Path | None = None,
    title: str = "Per-Layer Convergence Iterations",
) -> Any:
    """Bar chart showing iteration count per layer.

    Returns the matplotlib Figure.  If *save_path* is given the chart is
    also saved as a PNG.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, len(stats["layers"]) * 0.5), 4))
    ax.bar(stats["layers"], stats["iterations"], color="#4C9AFF", edgecolor="white")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Iterations")
    ax.set_title(title)
    mean_val = stats["mean_iter"]
    ax.axhline(mean_val, color="red", linestyle="--", label=f"mean={mean_val:.1f}")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150)
    plt.close(fig)
    return fig


def plot_delta_curve(
    stats: dict[str, Any],
    save_path: str | Path | None = None,
    title: str = "Per-Layer Convergence Delta",
) -> Any:
    """Line chart showing the convergence delta per layer.

    Returns the matplotlib Figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, len(stats["layers"]) * 0.5), 4))
    ax.plot(stats["layers"], stats["deltas"], marker="o", color="#FF6B6B", linewidth=2)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Scaled Delta")
    ax.set_title(title)
    mean_d = stats["mean_delta"]
    ax.axhline(mean_d, color="gray", linestyle="--", label=f"mean={mean_d:.4f}")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150)
    plt.close(fig)
    return fig


def plot_convergence_heatmap(
    stats_list: list[dict[str, Any]],
    save_path: str | Path | None = None,
    title: str = "Convergence Iterations Heatmap",
) -> Any:
    """Heatmap of iteration counts across multiple forward passes.

    *stats_list* is a list of dicts returned by ``collect_convergence_stats``
    (one per forward pass / token position).  Rows are forward passes, columns
    are layers.

    Returns the matplotlib Figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.array([s["iterations"] for s in stats_list])
    fig, ax = plt.subplots(figsize=(max(6, data.shape[1] * 0.6), max(4, data.shape[0] * 0.3)))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Forward Pass")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Iterations")
    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150)
    plt.close(fig)
    return fig
