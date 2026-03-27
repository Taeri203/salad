"""Smoke tests for salad_kit.self_play module."""

from __future__ import annotations

import torch
import torch.nn as nn

from salad_kit.self_play import SelfPlayConfig, SelfPlayTrainer, run_self_play


class _FakeTokenizer:
    eos_token = "<eos>"

    def __call__(self, text: str, return_tensors: str = "pt", **kw):
        ids = torch.randint(0, 32, (1, 8))
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "fake answer"


class _FakeOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.loss = logits.sum() * 0 + 0.5  # differentiable dummy loss


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 32)
        self._salad_last_mean_iter = 3.0

    def forward(self, input_ids=None, labels=None, **kw):
        x = input_ids.float() if input_ids is not None else torch.zeros(1, 8)
        logits = self.linear(x)
        out = _FakeOutput(logits)
        out.loss = logits.mean()
        return out

    def generate(self, input_ids=None, **kw):
        self._salad_last_mean_iter = float(torch.randint(1, 10, (1,)).item())
        return torch.randint(0, 32, (1, 12))

    def train(self, mode=True):
        return super().train(mode)

    def eval(self):
        return super().eval()


class TestSelfPlayTrainer:
    def test_generate_with_convergence(self) -> None:
        model = _FakeModel()
        tok = _FakeTokenizer()
        trainer = SelfPlayTrainer(model, tok, SelfPlayConfig(max_new_tokens=8))
        text, iters = trainer.generate_with_convergence("Hello?")
        assert isinstance(text, str)
        assert isinstance(iters, float)

    def test_self_play_round(self) -> None:
        model = _FakeModel()
        tok = _FakeTokenizer()
        cfg = SelfPlayConfig(n_candidates=3, temperatures=[0.5, 0.9, 1.2])
        trainer = SelfPlayTrainer(model, tok, cfg)
        results = trainer.self_play_round(["Q1", "Q2"])
        assert len(results) == 2
        assert "best" in results[0]
        assert "worst" in results[0]

    def test_train_step_returns_tensor(self) -> None:
        model = _FakeModel()
        tok = _FakeTokenizer()
        cfg = SelfPlayConfig(n_candidates=2, temperatures=[0.5, 1.5])
        trainer = SelfPlayTrainer(model, tok, cfg)
        results = trainer.self_play_round(["Q1"])
        loss = trainer.train_step(results)
        assert isinstance(loss, torch.Tensor)


class TestRunSelfPlay:
    def test_smoke(self) -> None:
        model = _FakeModel()
        tok = _FakeTokenizer()
        cfg = SelfPlayConfig(
            rounds=2,
            questions_per_round=2,
            n_candidates=2,
            temperatures=[0.5, 1.5],
            max_new_tokens=4,
        )
        summary = run_self_play(model, tok, ["Q1", "Q2", "Q3"], config=cfg)
        assert "history" in summary
        assert len(summary["history"]) == 2
        assert "best_avg_iter" in summary
