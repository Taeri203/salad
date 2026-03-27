"""Integration tests for real HuggingFace model families.

Run with:
    pytest tests/integration/ -m integration -v --timeout=600

These tests download real models and require network + GPU/CPU resources.
They are skipped by default in CI (`pytest -m "not integration"`).
"""

from __future__ import annotations

import pytest
import torch

from salad_kit import SALADInjector
from salad_kit.detector import ModelDetector

pytestmark = pytest.mark.integration

MODEL_SPECS: list[dict] = [
    {
        "id": "qwen",
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "qwen2",
        "dtype": torch.float32,
        "prompt": "What is SALAD Kit?",
    },
    {
        "id": "llama",
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "family": "llama",
        "dtype": torch.float32,
        "prompt": "Explain recursive inference in one sentence.",
    },
    {
        "id": "gemma",
        "name": "google/gemma-3-1b-pt",
        "family": "gemma3",
        "dtype": torch.float32,
        "prompt": "How does convergence gating work?",
    },
    {
        "id": "mistral",
        "name": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "mistral",
        "dtype": torch.float16,
        "prompt": "What is iterative refinement?",
    },
    {
        "id": "phi",
        "name": "microsoft/phi-2",
        "family": "phi",
        "dtype": torch.float32,
        "prompt": "Describe convergence in neural networks.",
    },
]


def _load_model_and_tokenizer(spec: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec["name"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["name"],
        torch_dtype=spec.get("dtype", torch.float32),
        trust_remote_code=True,
    )
    return model, tokenizer


@pytest.fixture(params=MODEL_SPECS, ids=[s["id"] for s in MODEL_SPECS])
def model_spec(request):
    return request.param


class TestDetection:
    def test_model_detected(self, model_spec):
        try:
            model, _ = _load_model_and_tokenizer(model_spec)
        except Exception as e:
            pytest.skip(f"Model download failed: {e}")
        spec = ModelDetector.detect(model)
        assert spec.family == model_spec["family"], (
            f"Expected family {model_spec['family']}, got {spec.family}"
        )
        assert spec.num_layers > 0
        assert spec.layer_container_path == "model.layers"


class TestInjectAndForward:
    def test_inject_preserves_generate(self, model_spec):
        try:
            model, tokenizer = _load_model_and_tokenizer(model_spec)
        except Exception as e:
            pytest.skip(f"Model download failed: {e}")
        model = SALADInjector.inject(
            model,
            convergence_threshold=0.01,
            max_iter=5,
            recursive=False,
        )
        device = next(model.parameters()).device
        inputs = tokenizer(model_spec["prompt"], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=16)

        decoded = tokenizer.decode(output[0], skip_special_tokens=True)
        assert len(decoded) > 0
        assert model._salad_last_mean_iter >= 1.0

    def test_convergence_metadata_populated(self, model_spec):
        try:
            model, tokenizer = _load_model_and_tokenizer(model_spec)
        except Exception as e:
            pytest.skip(f"Model download failed: {e}")
        model = SALADInjector.inject(model, max_iter=3, recursive=False)
        device = next(model.parameters()).device
        inputs = tokenizer(model_spec["prompt"], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            _ = model(**inputs)

        assert hasattr(model, "_salad_last_convergence_score")
        assert hasattr(model, "_salad_last_mean_iter")
        assert model._salad_last_convergence_score >= 0.0


class TestRecursiveGeneration:
    def test_recursive_produces_output(self, model_spec):
        try:
            model, tokenizer = _load_model_and_tokenizer(model_spec)
        except Exception as e:
            pytest.skip(f"Model download failed: {e}")
        model = SALADInjector.inject(
            model,
            max_iter=3,
            recursive=True,
            max_recursion=2,
        )
        device = next(model.parameters()).device
        inputs = tokenizer(model_spec["prompt"], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=16)

        assert output.shape[1] > inputs["input_ids"].shape[1]
