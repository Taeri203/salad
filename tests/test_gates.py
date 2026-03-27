"""Direct unit tests for salad_kit.gates (ConvergenceGate)."""

from __future__ import annotations

import pytest
import torch

from salad_kit.gates import ConvergenceGate, ConvergenceGateConfig, GateDecision


class TestConvergenceGateConfig:
    def test_defaults(self) -> None:
        cfg = ConvergenceGateConfig()
        assert cfg.threshold == 0.01
        assert cfg.max_iter == 20
        assert cfg.eps == 1e-8
        assert cfg.trainable_threshold is True
        assert cfg.trainable_scale is True


class TestConvergenceGate:
    def test_identical_inputs_converge(self) -> None:
        gate = ConvergenceGate()
        x = torch.randn(2, 4)
        dec = gate(x, x.clone())
        assert dec.converged is True
        assert dec.delta.item() == pytest.approx(0.0, abs=1e-6)

    def test_very_different_inputs_not_converged(self) -> None:
        gate = ConvergenceGate(ConvergenceGateConfig(threshold=0.001))
        a = torch.ones(2, 4)
        b = torch.ones(2, 4) * 100
        dec = gate(a, b)
        assert dec.converged is False

    def test_returns_gate_decision(self) -> None:
        gate = ConvergenceGate()
        a = torch.randn(1, 8)
        b = torch.randn(1, 8)
        dec = gate(a, b)
        assert isinstance(dec, GateDecision)
        assert isinstance(dec.converged, bool)
        assert isinstance(dec.delta, torch.Tensor)
        assert isinstance(dec.scaled_delta, torch.Tensor)

    def test_trainable_parameters(self) -> None:
        cfg = ConvergenceGateConfig(trainable_threshold=True, trainable_scale=True)
        gate = ConvergenceGate(cfg)
        params = list(gate.parameters())
        assert len(params) == 2
        for p in params:
            assert p.requires_grad is True

    def test_non_trainable_parameters(self) -> None:
        cfg = ConvergenceGateConfig(trainable_threshold=False, trainable_scale=False)
        gate = ConvergenceGate(cfg)
        trainable = [p for p in gate.parameters() if p.requires_grad]
        assert len(trainable) == 0

    def test_fp32_safety(self) -> None:
        gate = ConvergenceGate()
        assert gate.threshold.dtype == torch.float32
        assert gate.scale.dtype == torch.float32

    def test_gradient_flows_through_scaled_delta(self) -> None:
        gate = ConvergenceGate()
        a = torch.randn(1, 4, requires_grad=True)
        b = torch.randn(1, 4)
        dec = gate(a, b)
        dec.scaled_delta.backward()
        assert gate.scale.grad is not None

    def test_scale_relu_ensures_positive(self) -> None:
        gate = ConvergenceGate()
        gate.scale.data = torch.tensor(-5.0)
        a = torch.randn(2, 4)
        b = torch.randn(2, 4)
        dec = gate(a, b)
        assert dec.scaled_delta.item() >= 0.0

    def test_threshold_relu_clamps_negative(self) -> None:
        gate = ConvergenceGate()
        gate.threshold.data = torch.tensor(-1.0)
        a = torch.randn(2, 4)
        b = a + 0.001
        dec = gate(a, b)
        # relu(-1.0) = 0, so threshold is 0 and scaled_delta > 0 → not converged
        assert dec.converged is False
