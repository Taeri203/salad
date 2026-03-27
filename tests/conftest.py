"""Shared fixtures for salad_kit unit tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn


class _Block(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.lin(x)


class _TupleBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> tuple:
        return (self.lin(x), torch.zeros(1))


class _DummyCfg:
    model_type = "llama"


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class DummyModel(nn.Module):
    """Minimal CausalLM-like model with ModuleList layers."""

    def __init__(self, d: int = 16, n_layers: int = 3, vocab: int = 32) -> None:
        super().__init__()
        self.config = _DummyCfg()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])
        self._d = d
        self._vocab = vocab
        self.head = nn.Linear(d, vocab)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ):
        x = input_ids.float() if input_ids is not None else torch.zeros(1, 1, self._d)
        for layer in self.model.layers:
            x = layer(x)
        logits = self.head(x)
        return _Out(logits)

    def generate(self, input_ids: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if input_ids is None:
            return torch.zeros(1, 1, dtype=torch.long)
        new_tokens = torch.zeros(
            input_ids.shape[0], 2, dtype=input_ids.dtype, device=input_ids.device,
        )
        return torch.cat([input_ids, new_tokens], dim=1)


class DummyTupleModel(nn.Module):
    """Model whose layers return tuples."""

    def __init__(self, d: int = 16, n_layers: int = 2, vocab: int = 32) -> None:
        super().__init__()
        self.config = _DummyCfg()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TupleBlock(d) for _ in range(n_layers)])
        self._d = d
        self.head = nn.Linear(d, vocab)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs,
    ):
        x = input_ids.float() if input_ids is not None else torch.zeros(1, 1, self._d)
        for layer in self.model.layers:
            x = layer(x)[0]
        logits = self.head(x)
        return _Out(logits)

    def generate(self, input_ids: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        if input_ids is None:
            return torch.zeros(1, 1, dtype=torch.long)
        new_tokens = torch.zeros(
            input_ids.shape[0], 2, dtype=input_ids.dtype, device=input_ids.device,
        )
        return torch.cat([input_ids, new_tokens], dim=1)


class NoLayerModel(nn.Module):
    """Model with no recognisable layer container (for fallback / error tests)."""

    def __init__(self) -> None:
        super().__init__()
        self.config = _DummyCfg()
        self.linear = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor, **kwargs):
        return self.linear(x)


@pytest.fixture
def dummy_model():
    return DummyModel()


@pytest.fixture
def dummy_tuple_model():
    return DummyTupleModel()


@pytest.fixture
def no_layer_model():
    return NoLayerModel()
