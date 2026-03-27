"""Smoke tests for salad_kit.visualization module."""

from __future__ import annotations

from pathlib import Path

import pytest

from salad_kit.visualization import (
    collect_convergence_stats,
    plot_convergence_heatmap,
    plot_delta_curve,
    plot_layer_iterations,
)

pytest.importorskip("matplotlib")


def _make_stats(n_layers: int = 4) -> dict:
    """Create a synthetic stats dict."""
    return {
        "layers": list(range(n_layers)),
        "iterations": [2, 5, 1, 3][:n_layers],
        "deltas": [0.01, 0.05, 0.002, 0.03][:n_layers],
        "mean_iter": 2.75,
        "mean_delta": 0.023,
    }


class TestCollectConvergenceStats:
    def test_raises_without_injection(self) -> None:
        import torch.nn as nn

        m = nn.Linear(4, 4)
        with pytest.raises(ValueError, match="not been injected"):
            collect_convergence_stats(m)


class TestPlotLayerIterations:
    def test_creates_file(self, tmp_path: Path) -> None:
        stats = _make_stats()
        out = tmp_path / "iters.png"
        fig = plot_layer_iterations(stats, save_path=out)
        assert out.exists()
        assert out.stat().st_size > 0
        assert fig is not None

    def test_no_save(self) -> None:
        stats = _make_stats()
        fig = plot_layer_iterations(stats)
        assert fig is not None


class TestPlotDeltaCurve:
    def test_creates_file(self, tmp_path: Path) -> None:
        stats = _make_stats()
        out = tmp_path / "delta.png"
        fig = plot_delta_curve(stats, save_path=out)
        assert out.exists()
        assert out.stat().st_size > 0
        assert fig is not None


class TestPlotConvergenceHeatmap:
    def test_creates_file(self, tmp_path: Path) -> None:
        stats_list = [_make_stats() for _ in range(3)]
        out = tmp_path / "heatmap.png"
        fig = plot_convergence_heatmap(stats_list, save_path=out)
        assert out.exists()
        assert out.stat().st_size > 0
        assert fig is not None
