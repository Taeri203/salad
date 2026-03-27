"""Token-level hallucination risk detection via convergence instability.

During generation, layers with high convergence delta indicate the model
is "uncertain" — the hidden representation is still shifting significantly
between input and output of that layer.  Tokens produced during these
unstable forward passes are more likely to be hallucinated.

Usage::

    from salad_kit.hallucination import HallucinationDetector

    detector = HallucinationDetector(model, tokenizer)
    result = detector.generate("세종대왕이 한글을 만든 연도는?")
    print(result.annotated)
    # "세종대왕이 한글을 만든 연도는 [1443:0.41←위험] [년:0.12] ..."
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import LogitsProcessor



@dataclass
class TokenRisk:
    token_id: int
    token_str: str
    score: float
    is_risky: bool


@dataclass
class DetectionResult:
    question: str
    answer: str
    annotated: str
    tokens: list[TokenRisk] = field(default_factory=list)
    mean_score: float = 0.0
    max_score: float = 0.0
    risky_count: int = 0
    risky_ratio: float = 0.0

    @property
    def per_layer_summary(self) -> str:
        if not self.tokens:
            return ""
        lines = []
        for t in self.tokens:
            marker = "←위험" if t.is_risky else ""
            lines.append(f"  [{t.token_str}:{t.score:.2f}{marker}]")
        return " ".join(lines)


class _ScoreCapture(LogitsProcessor):
    """Capture convergence score after each forward step."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.scores: list[float] = []

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        s = getattr(self.model, "_salad_last_convergence_score", 0.0)
        self.scores.append(float(s))
        return scores


class HallucinationDetector:
    """Detect potential hallucination tokens using SALAD convergence scores.

    Parameters
    ----------
    model : torch.nn.Module
        SALAD-injected model (``SALADInjector.inject()`` must have been called).
    tokenizer
        HuggingFace tokenizer for the model.
    threshold : float
        Convergence score above which a token is considered risky.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        threshold: float = 0.40,
    ):
        if not getattr(model, "_salad_injected", False):
            raise ValueError("Model must be SALAD-injected first.")
        self.model = model
        self.tokenizer = tokenizer
        self.threshold = threshold

    def generate(
        self,
        question: str,
        *,
        max_new_tokens: int = 150,
        do_sample: bool = True,
        temperature: float = 0.6,
        top_k: int = 20,
        top_p: float = 0.95,
        repetition_penalty: float = 1.5,
        use_chat_template: bool = True,
    ) -> DetectionResult:
        """Generate answer and annotate each token with hallucination risk."""

        if use_chat_template:
            messages = [{"role": "user", "content": question}]
            try:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except (TypeError, KeyError):
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text = question

        device = next(self.model.parameters()).device
        inputs = self.tokenizer(text, return_tensors="pt").to(device)
        input_len = inputs["input_ids"].shape[1]

        capture = _ScoreCapture(self.model)

        self.model.eval()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                logits_processor=[capture],
            )

        new_ids = output_ids[0][input_len:]
        answer = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        tokens: list[TokenRisk] = []
        scores = capture.scores

        for i, tid in enumerate(new_ids.tolist()):
            tok_str = self.tokenizer.decode([tid])
            if tok_str in ("", "<|endoftext|>", "<|im_end|>"):
                continue
            score = scores[i] if i < len(scores) else 0.0
            is_risky = score >= self.threshold
            tokens.append(TokenRisk(
                token_id=tid,
                token_str=tok_str,
                score=score,
                is_risky=is_risky,
            ))

        if tokens:
            all_scores = [t.score for t in tokens]
            mean_s = sum(all_scores) / len(all_scores)
            max_s = max(all_scores)
            risky_n = sum(1 for t in tokens if t.is_risky)
        else:
            mean_s, max_s, risky_n = 0.0, 0.0, 0

        annotated = self._format_annotated(tokens)

        return DetectionResult(
            question=question,
            answer=answer,
            annotated=annotated,
            tokens=tokens,
            mean_score=mean_s,
            max_score=max_s,
            risky_count=risky_n,
            risky_ratio=risky_n / max(1, len(tokens)),
        )

    def _format_annotated(self, tokens: list[TokenRisk]) -> str:
        parts: list[str] = []
        for t in tokens:
            s = t.token_str
            if t.is_risky:
                parts.append(f"[{s}:{t.score:.2f}←위험]")
            else:
                parts.append(f"[{s}:{t.score:.2f}]")
        return "".join(parts)
