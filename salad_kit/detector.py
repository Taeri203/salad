"""Model architecture detection and decoder layer lookup."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch.nn as nn


@dataclass
class ModelSpec:
    """Detected model metadata required by injector."""

    family: str
    layer_container_path: str
    num_layers: int


class ModelDetector:
    """Detect and validate the decoder stack for common CausalLM families."""

    _PREFERRED_PATHS = (
        "model.layers",  # llama/qwen/gemma/mistral/phi
        "transformer.h",  # gpt2-like
        "gpt_neox.layers",  # neox-like
    )

    @classmethod
    def detect(cls, model: nn.Module) -> ModelSpec:
        family = str(getattr(getattr(model, "config", None), "model_type", "unknown"))
        for path in cls._PREFERRED_PATHS:
            layers = cls._get_module_by_path(model, path)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return ModelSpec(family=family, layer_container_path=path, num_layers=len(layers))

        fallback = cls._find_largest_module_list(model)
        if fallback is None:
            raise ValueError("Failed to detect decoder layer container for model.")
        path, layers = fallback
        return ModelSpec(family=family, layer_container_path=path, num_layers=len(layers))

    @classmethod
    def get_layers(cls, model: nn.Module, spec: ModelSpec) -> nn.ModuleList:
        layers = cls._get_module_by_path(model, spec.layer_container_path)
        if not isinstance(layers, nn.ModuleList):
            raise ValueError(f"Invalid layer path: {spec.layer_container_path}")
        return layers

    @staticmethod
    def _get_module_by_path(root: nn.Module, path: str) -> nn.Module | None:
        cur: nn.Module | None = root
        for part in path.split("."):
            if cur is None or not hasattr(cur, part):
                return None
            cur = getattr(cur, part)
        return cur

    @classmethod
    def _find_largest_module_list(cls, model: nn.Module) -> tuple[str, nn.ModuleList] | None:
        candidates: list[tuple[str, nn.ModuleList]] = []

        def walk(module: nn.Module, prefix: str) -> Iterable[tuple[str, nn.Module]]:
            for name, child in module.named_children():
                child_path = f"{prefix}.{name}" if prefix else name
                yield child_path, child
                yield from walk(child, child_path)

        for path, node in walk(model, ""):
            if isinstance(node, nn.ModuleList) and len(node) > 0:
                candidates.append((path, node))

        if not candidates:
            return None
        candidates.sort(key=lambda item: len(item[1]), reverse=True)
        return candidates[0]

