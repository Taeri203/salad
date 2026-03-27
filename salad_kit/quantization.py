"""Quantization detection and compatibility helpers for SALAD Kit.

Supports GPTQ, AWQ, and bitsandbytes (int8/int4) quantized models.
Gate parameters are always kept in fp32 regardless of base model precision.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .utils import Precision, resolve_torch_dtype


def is_quantized(model: nn.Module) -> bool:
    """Detect whether *model* uses a known quantization scheme."""
    config = getattr(model, "config", None)
    if config is None:
        return False
    if getattr(config, "quantization_config", None) is not None:
        return True
    for name, module in model.named_modules():
        cls_name = type(module).__name__
        if cls_name in (
            "QuantLinear",          # GPTQ (auto-gptq)
            "WQLinear_GEMM",        # AWQ
            "Linear4bit",           # bitsandbytes int4
            "Linear8bitLt",         # bitsandbytes int8
        ):
            return True
    return False


def detect_quantization_type(model: nn.Module) -> str:
    """Return a string tag describing the quantization method.

    Returns one of: ``"gptq"``, ``"awq"``, ``"bnb_int4"``, ``"bnb_int8"``,
    ``"none"``.
    """
    for _, module in model.named_modules():
        cls_name = type(module).__name__
        if cls_name == "QuantLinear":
            return "gptq"
        if cls_name == "WQLinear_GEMM":
            return "awq"
        if cls_name == "Linear4bit":
            return "bnb_int4"
        if cls_name == "Linear8bitLt":
            return "bnb_int8"
    return "none"


def ensure_gate_dtype(gate: nn.Module) -> None:
    """Ensure all gate parameters stay in fp32 for numerical stability."""
    for param in gate.parameters():
        if param.dtype != torch.float32:
            param.data = param.data.float()


def resolve_model_dtype(
    model: nn.Module, precision: Precision | None = None,
) -> torch.dtype:
    """Determine the working dtype for a model.

    If *precision* is given it takes precedence.  Otherwise the dtype is
    inferred from the first floating-point parameter of the model.
    """
    if precision is not None:
        resolved = resolve_torch_dtype(precision)
        if resolved is not None:
            return resolved

    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float32
