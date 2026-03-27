"""Tests for salad_kit.quantization module."""

from __future__ import annotations

import torch
import torch.nn as nn

from salad_kit.gates import ConvergenceGate, ConvergenceGateConfig
from salad_kit.quantization import (
    detect_quantization_type,
    ensure_gate_dtype,
    is_quantized,
    resolve_model_dtype,
)


class _FakeQuantConfig:
    quantization_config = {"bits": 4}


class _FakeConfig:
    quantization_config = None


class _FakeLinear4bit(nn.Module):
    class_name = "Linear4bit"

    def __init__(self) -> None:
        super().__init__()

# Dynamically set the class name so it matches detection logic
_FakeLinear4bit.__name__ = "Linear4bit"


class _FakeLinear8bitLt(nn.Module):
    def __init__(self) -> None:
        super().__init__()

_FakeLinear8bitLt.__name__ = "Linear8bitLt"


class _FakeQuantLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()

_FakeQuantLinear.__name__ = "QuantLinear"


class _FakeWQLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()

_FakeWQLinear.__name__ = "WQLinear_GEMM"


class _QuantModel(nn.Module):
    def __init__(self, quant_cls: type) -> None:
        super().__init__()
        self.config = _FakeConfig()
        self.layer = quant_cls()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _PlainModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _FakeConfig()
        self.linear = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestIsQuantized:
    def test_plain_model_not_quantized(self) -> None:
        assert is_quantized(_PlainModel()) is False

    def test_no_config(self) -> None:
        m = nn.Linear(4, 4)
        assert is_quantized(m) is False

    def test_quantization_config_attribute(self) -> None:
        m = nn.Linear(4, 4)
        m.config = _FakeQuantConfig()  # type: ignore[attr-defined]
        assert is_quantized(m) is True

    def test_linear4bit_detected(self) -> None:
        assert is_quantized(_QuantModel(_FakeLinear4bit)) is True

    def test_linear8bit_detected(self) -> None:
        assert is_quantized(_QuantModel(_FakeLinear8bitLt)) is True


class TestDetectQuantizationType:
    def test_gptq(self) -> None:
        assert detect_quantization_type(_QuantModel(_FakeQuantLinear)) == "gptq"

    def test_awq(self) -> None:
        assert detect_quantization_type(_QuantModel(_FakeWQLinear)) == "awq"

    def test_bnb_int4(self) -> None:
        assert detect_quantization_type(_QuantModel(_FakeLinear4bit)) == "bnb_int4"

    def test_bnb_int8(self) -> None:
        assert detect_quantization_type(_QuantModel(_FakeLinear8bitLt)) == "bnb_int8"

    def test_none(self) -> None:
        assert detect_quantization_type(_PlainModel()) == "none"


class TestEnsureGateDtype:
    def test_converts_fp16_to_fp32(self) -> None:
        gate = ConvergenceGate(ConvergenceGateConfig())
        for p in gate.parameters():
            p.data = p.data.half()
        ensure_gate_dtype(gate)
        for p in gate.parameters():
            assert p.dtype == torch.float32

    def test_fp32_unchanged(self) -> None:
        gate = ConvergenceGate(ConvergenceGateConfig())
        ensure_gate_dtype(gate)
        for p in gate.parameters():
            assert p.dtype == torch.float32


class TestResolveModelDtype:
    def test_explicit_precision(self) -> None:
        m = _PlainModel()
        assert resolve_model_dtype(m, "fp16") == torch.float16
        assert resolve_model_dtype(m, "bf16") == torch.bfloat16
        assert resolve_model_dtype(m, "fp32") == torch.float32

    def test_infer_from_model(self) -> None:
        m = _PlainModel()
        assert resolve_model_dtype(m) == torch.float32

    def test_no_params_default(self) -> None:
        m = nn.Module()
        assert resolve_model_dtype(m) == torch.float32

    def test_int8_precision_falls_back(self) -> None:
        m = _PlainModel()
        dt = resolve_model_dtype(m, "int8")
        assert dt == torch.float32
