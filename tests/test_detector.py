"""Tests for ModelDetector."""

import pytest
import torch.nn as nn

from salad_kit.detector import ModelDetector


class TestDetect:
    def test_detects_model_layers_path(self, dummy_model):
        spec = ModelDetector.detect(dummy_model)
        assert spec.layer_container_path == "model.layers"
        assert spec.num_layers == 3
        assert spec.family == "llama"

    def test_fallback_detection(self):
        class Odd(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("C", (), {"model_type": "custom"})()
                self.backbone = nn.Module()
                self.backbone.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])

        model = Odd()
        spec = ModelDetector.detect(model)
        assert spec.num_layers == 5
        assert "blocks" in spec.layer_container_path

    def test_no_layers_raises(self, no_layer_model):
        with pytest.raises(ValueError, match="Failed to detect"):
            ModelDetector.detect(no_layer_model)


class TestGetLayers:
    def test_get_layers_returns_module_list(self, dummy_model):
        spec = ModelDetector.detect(dummy_model)
        layers = ModelDetector.get_layers(dummy_model, spec)
        assert isinstance(layers, nn.ModuleList)
        assert len(layers) == spec.num_layers
