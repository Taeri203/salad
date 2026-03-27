"""Tests for SALADInjector."""

import torch

from salad_kit import SALADInjector


class TestInject:
    def test_basic_inject(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=False)
        assert model._salad_injected is True
        x = torch.randn(2, 4, 16)
        out = model(input_ids=x)
        assert hasattr(out, "logits")
        assert hasattr(model, "_salad_last_mean_iter")

    def test_idempotent(self, dummy_model):
        m1 = SALADInjector.inject(dummy_model, recursive=False)
        m2 = SALADInjector.inject(m1, recursive=False)
        assert m1 is m2

    def test_tuple_output_layers(self, dummy_tuple_model):
        model = SALADInjector.inject(dummy_tuple_model, recursive=False)
        x = torch.randn(2, 4, 16)
        out = model(input_ids=x)
        assert hasattr(out, "logits")

    def test_convergence_metadata(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=False)
        x = torch.randn(1, 3, 16)
        _ = model(input_ids=x)
        assert isinstance(model._salad_last_convergence_score, float)
        assert isinstance(model._salad_last_mean_iter, float)
        assert model._salad_last_mean_iter >= 1.0

    def test_with_recursive(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=True, max_recursion=2)
        assert model._salad_recursive_patched is True

    def test_max_iter_respected(self, dummy_model):
        model = SALADInjector.inject(dummy_model, max_iter=3, recursive=False)
        x = torch.randn(1, 2, 16)
        _ = model(input_ids=x)
        from salad_kit.detector import ModelDetector
        layers = ModelDetector.get_layers(model, model._salad_spec)
        for layer in layers:
            assert layer._salad_last_iter <= 3
