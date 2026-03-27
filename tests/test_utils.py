"""Unit tests for salad_kit.utils module."""

from __future__ import annotations

from unittest.mock import patch

import torch

from salad_kit.utils import pick_device, resolve_torch_dtype


class TestPickDevice:
    def test_preferred_overrides(self) -> None:
        assert pick_device("cpu") == "cpu"
        assert pick_device("cuda:1") == "cuda:1"

    def test_default_cpu_when_no_gpu(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            with patch.object(torch.backends, "mps", create=True) as mock_mps:
                mock_mps.is_available.return_value = False
                assert pick_device() == "cpu"

    def test_cuda_preferred(self) -> None:
        with patch("torch.cuda.is_available", return_value=True):
            assert pick_device() == "cuda"

    def test_none_preferred_returns_auto(self) -> None:
        result = pick_device(None)
        assert isinstance(result, str)
        assert len(result) > 0


class TestResolveTorchDtype:
    def test_fp32(self) -> None:
        assert resolve_torch_dtype("fp32") is torch.float32

    def test_fp16(self) -> None:
        assert resolve_torch_dtype("fp16") is torch.float16

    def test_bf16(self) -> None:
        assert resolve_torch_dtype("bf16") is torch.bfloat16

    def test_int8_returns_none(self) -> None:
        assert resolve_torch_dtype("int8") is None

    def test_int4_returns_none(self) -> None:
        assert resolve_torch_dtype("int4") is None
