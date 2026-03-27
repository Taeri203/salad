"""Tests for gate-only training loop."""

import torch
from torch.utils.data import Dataset

from salad_kit import SALADInjector


class _TinyDataset(Dataset):
    def __init__(self, d: int = 16, vocab: int = 32, n: int = 8, seq_len: int = 6):
        self.samples = []
        for _ in range(n):
            ids = torch.randint(0, vocab, (seq_len,))
            self.samples.append({
                "input_ids": torch.randn(seq_len, d),
                "labels": ids,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class TestTrainGates:
    def test_gate_params_update(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=False)
        ds = _TinyDataset(d=16, vocab=32)

        gate_before = {}
        for name, p in model.named_parameters():
            if ".gate." in name:
                gate_before[name] = p.clone().detach()

        assert len(gate_before) > 0, "No gate params found"

        stats = SALADInjector.train_gates(model, dataset=ds, epochs=2, lr=1e-2, batch_size=4)
        assert "loss" in stats

        changed = False
        for name, p in model.named_parameters():
            if ".gate." in name and name in gate_before:
                if not torch.equal(p.detach(), gate_before[name]):
                    changed = True
                    break
        assert changed, "Gate parameters did not change after training"

    def test_base_weights_frozen(self, dummy_model):
        model = SALADInjector.inject(dummy_model, recursive=False)
        ds = _TinyDataset(d=16, vocab=32)

        base_before = {}
        for name, p in model.named_parameters():
            if ".gate." not in name:
                base_before[name] = p.clone().detach()

        SALADInjector.train_gates(model, dataset=ds, epochs=1, lr=1e-2, batch_size=4)

        for name, p in model.named_parameters():
            if ".gate." not in name and name in base_before:
                assert torch.equal(p.detach(), base_before[name]), f"Base param {name} changed"

    def test_no_gates_raises(self, no_layer_model):
        import pytest
        with pytest.raises(ValueError):
            SALADInjector.train_gates(no_layer_model, dataset=[], epochs=1)
