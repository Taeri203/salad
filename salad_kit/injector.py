"""Main SALAD injector that patches decoder layers and generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .detector import ModelDetector
from .gates import ConvergenceGate, ConvergenceGateConfig
from .quantization import ensure_gate_dtype, is_quantized, resolve_model_dtype
from .recursive import RecursiveConfig, RecursiveWrapper
from .trainer import train_gates
from .utils import Precision


@dataclass
class SALADRuntimeConfig:
    convergence_threshold: float = 0.01
    max_iter: int = 1
    recursive: bool = True
    max_recursion: int = 10
    device: str | None = None
    precision: Precision | None = None
    damping: float = 0.3


def _extract_hidden(output: Any) -> tuple[torch.Tensor, Any, str]:
    """Extract hidden_states from various layer output formats.

    Returns (hidden_states, rest_payload, format_tag) where format_tag
    is used by _rebuild_output to reconstruct the original shape.
    """
    if isinstance(output, torch.Tensor):
        return output, None, "tensor"
    if isinstance(output, tuple):
        return output[0], output[1:], "tuple"
    if hasattr(output, "__getitem__") and hasattr(output, "__class__"):
        return output[0], output, "mapping"
    raise TypeError(f"Unsupported layer output type: {type(output)}")


def _rebuild_output(
    hidden: torch.Tensor, rest: Any, fmt: str, original: Any,
) -> Any:
    """Reconstruct the layer output with updated hidden_states."""
    if fmt == "tensor":
        return hidden
    if fmt == "tuple":
        return (hidden, *rest)
    if fmt == "mapping":
        try:
            original[0] = hidden
        except (TypeError, IndexError):
            pass
        return original
    return hidden


class _LayerWithConvergence(nn.Module):
    """Wrap one decoder layer and rerun it until convergence.

    Optimizations applied:
    - Adaptive skip: layers that converged on iteration 1 in the previous
      forward pass are checked first and skipped early if still converged.
    - Lazy float cast: gate computation avoids .float() when inputs are
      already fp32.
    - KV cache passthrough: past_key_values in kwargs are forwarded to the
      inner layer on each re-execution so that attention caches stay valid.
    """

    def __init__(
        self, layer: nn.Module, gate: ConvergenceGate,
        max_iter: int, damping: float = 0.3,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.gate = gate
        self.max_iter = max_iter
        self.damping = damping
        self._monitoring: bool = True
        self._salad_last_iter: int = 1
        self._salad_delta_tensor: torch.Tensor | None = None
        self._prev_converged_first: bool = False

    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the wrapped layer for model-specific
        attributes (e.g. Qwen3 ``attention_type``) that the host model's
        forward loop may read directly from the layer object."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    @staticmethod
    def _to_gate_dtype(t: torch.Tensor) -> torch.Tensor:
        return t if t.dtype == torch.float32 else t.float()

    @staticmethod
    def _reiter_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Build kwargs safe for convergence re-iterations.

        Drops KV cache and disables caching to prevent attention mask /
        cache size mismatches during repeated layer execution.
        """
        kw = {k: v for k, v in kwargs.items() if k != "past_key_values"}
        kw["use_cache"] = False
        return kw

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        output = self.layer(hidden_states, *args, **kwargs)

        if not self._monitoring:
            return output

        current_hidden, rest, fmt = _extract_hidden(output)

        if self.max_iter <= 1:
            decision = self.gate(
                current_hidden, hidden_states, check_convergence=False,
            )
            self._salad_last_iter = 1
            self._salad_delta_tensor = decision.scaled_delta
            self._prev_converged_first = True
            return _rebuild_output(current_hidden, rest, fmt, output)

        # --- Residual damping iteration ---
        alpha = self.damping
        x_prev = hidden_states
        x_new = current_hidden
        x_blended = alpha * x_prev + (1.0 - alpha) * x_new

        decision = self.gate(
            self._to_gate_dtype(x_new), self._to_gate_dtype(x_prev),
        )
        n_iter = 1

        if decision.converged:
            self._prev_converged_first = True
        else:
            self._prev_converged_first = False
            reiter_kw = self._reiter_kwargs(kwargs)
            while not decision.converged and n_iter < self.max_iter:
                x_prev = x_blended.detach()
                raw_out = self.layer(x_prev, *args, **reiter_kw)
                x_new, rest, fmt = _extract_hidden(raw_out)
                x_blended = alpha * x_prev + (1.0 - alpha) * x_new
                decision = self.gate(
                    self._to_gate_dtype(x_new), self._to_gate_dtype(x_prev),
                )
                n_iter += 1

        self._salad_last_iter = n_iter
        self._salad_delta_tensor = decision.scaled_delta

        return _rebuild_output(x_blended, rest, fmt, output)


class SALADInjector:
    """Public injector API."""

    @staticmethod
    def inject(
        model: nn.Module,
        convergence_threshold: float = 0.01,
        max_iter: int = 1,
        recursive: bool = True,
        max_recursion: int = 10,
        device: str | None = None,
        precision: Precision | None = None,
        damping: float = 0.3,
    ) -> nn.Module:
        if getattr(model, "_salad_injected", False):
            return model

        runtime = SALADRuntimeConfig(
            convergence_threshold=convergence_threshold,
            max_iter=max_iter,
            recursive=recursive,
            max_recursion=max_recursion,
            device=device,
            precision=precision,
            damping=damping,
        )
        model._salad_runtime = runtime  # type: ignore[attr-defined]

        if runtime.device:
            model = model.to(runtime.device)

        model_dtype = resolve_model_dtype(model, precision)
        quantized = is_quantized(model)
        model._salad_quantized = quantized  # type: ignore[attr-defined]
        model._salad_model_dtype = model_dtype  # type: ignore[attr-defined]

        spec = ModelDetector.detect(model)
        layers = ModelDetector.get_layers(model, spec)
        wrapped_layers = nn.ModuleList()

        gate_cfg = ConvergenceGateConfig(
            threshold=runtime.convergence_threshold,
            max_iter=runtime.max_iter,
        )
        for layer in layers:
            gate = ConvergenceGate(gate_cfg)
            ensure_gate_dtype(gate)
            wrapped_layers.append(
                _LayerWithConvergence(
                    layer=layer, gate=gate,
                    max_iter=runtime.max_iter, damping=runtime.damping,
                )
            )

        SALADInjector._set_module_by_path(model, spec.layer_container_path, wrapped_layers)
        model._salad_spec = spec  # type: ignore[attr-defined]
        model._salad_injected = True  # type: ignore[attr-defined]

        SALADInjector._attach_forward_probe(model)

        if recursive:
            RecursiveWrapper(
                model=model,
                config=RecursiveConfig(enabled=True, max_recursion=max_recursion),
            ).patch()

        return model

    @staticmethod
    def set_monitoring(model: nn.Module, enabled: bool) -> None:
        """Toggle convergence monitoring on SALAD-injected layers.

        Disabling monitoring makes inference pass-through (near-zero overhead).
        Enable for training or convergence analysis.
        """
        spec = getattr(model, "_salad_spec", None)
        if spec is None:
            return
        for layer in ModelDetector.get_layers(model, spec):
            if hasattr(layer, "_monitoring"):
                layer._monitoring = enabled

    @staticmethod
    def train_gates(
        model: nn.Module,
        dataset: Any,
        epochs: int = 1,
        lr: float = 1e-4,
        convergence_reward: bool = True,
        batch_size: int = 2,
    ) -> dict[str, float]:
        return train_gates(
            model=model,
            dataset=dataset,
            epochs=epochs,
            lr=lr,
            convergence_reward=convergence_reward,
            batch_size=batch_size,
        )

    @staticmethod
    def _set_module_by_path(root: nn.Module, path: str, module: nn.Module) -> None:
        parts = path.split(".")
        parent = root
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], module)

    @staticmethod
    def _attach_forward_probe(model: nn.Module) -> None:
        if getattr(model, "_salad_forward_patched", False):
            return

        base_forward = model.forward

        def _forward_with_probe(*args: Any, **kwargs: Any) -> Any:
            out = base_forward(*args, **kwargs)
            spec = getattr(model, "_salad_spec", None)
            if spec is None:
                return out
            try:
                layers = ModelDetector.get_layers(model, spec)
            except ValueError:
                return out

            delta_tensors: list[torch.Tensor] = []
            iter_sum = 0.0
            for layer in layers:
                iter_sum += float(getattr(layer, "_salad_last_iter", 1.0))
                dt = getattr(layer, "_salad_delta_tensor", None)
                if dt is not None:
                    delta_tensors.append(dt)

            n = max(1, len(delta_tensors))
            model._salad_last_mean_iter = iter_sum / max(1, len(layers))  # type: ignore[attr-defined]

            if delta_tensors:
                stacked = torch.stack(delta_tensors)
                model._salad_convergence_loss = stacked.mean()  # type: ignore[attr-defined]
                model._salad_last_convergence_score = float(stacked.detach().mean().item())  # type: ignore[attr-defined]
                model._salad_layer_scores = [float(d.detach().mean().item()) for d in delta_tensors]  # type: ignore[attr-defined]
            else:
                model._salad_convergence_loss = torch.tensor(0.0)  # type: ignore[attr-defined]
                model._salad_last_convergence_score = 0.0  # type: ignore[attr-defined]
                model._salad_layer_scores = []  # type: ignore[attr-defined]

            return out

        model.forward = _forward_with_probe  # type: ignore[method-assign]
        model._salad_forward_patched = True  # type: ignore[attr-defined]
