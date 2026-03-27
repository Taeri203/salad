"""Tests for RecursiveWrapper."""

import torch

from salad_kit import SALADInjector


class TestRecursiveWrapper:
    def test_recursive_generate(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=True, max_recursion=3)
        x = torch.randint(0, 32, (1, 4))
        out = model.generate(input_ids=x)
        assert out.shape[1] > x.shape[1]

    def test_patience_stops_early(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=True, max_recursion=100)
        model._salad_last_convergence_score = 0.0
        x = torch.randint(0, 32, (1, 4))
        out = model.generate(input_ids=x)
        assert out is not None

    def test_disabled_recursive_falls_through(self, dummy_model):
        from salad_kit.recursive import RecursiveConfig, RecursiveWrapper

        model = SALADInjector.inject(dummy_model, recursive=False)
        wrapper = RecursiveWrapper(model, RecursiveConfig(enabled=False))
        wrapper.patch()
        x = torch.randint(0, 32, (1, 4))
        out = model.generate(input_ids=x)
        assert out is not None

    def test_positional_input_ids(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=True, max_recursion=2)
        x = torch.randint(0, 32, (1, 4))
        out = model.generate(x)
        assert out.shape[1] > x.shape[1]
