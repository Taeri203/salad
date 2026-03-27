"""Quality evaluation harness: MMLU subset and KorQuAD-style QA evaluation.

Provides vanilla-vs-SALAD comparison for generation quality.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch

from .reporter import BenchmarkResult

# ---------------------------------------------------------------------------
# MMLU-style multiple-choice evaluation (lightweight 5-shot subset)
# ---------------------------------------------------------------------------

MMLU_MINI_SAMPLES = [
    {
        "question": "What is the capital of France?",
        "choices": ["Berlin", "Madrid", "Paris", "Rome"],
        "answer": 2,
    },
    {
        "question": "Which element has atomic number 1?",
        "choices": ["Helium", "Hydrogen", "Lithium", "Carbon"],
        "answer": 1,
    },
    {
        "question": "What is 7 * 8?",
        "choices": ["54", "56", "58", "64"],
        "answer": 1,
    },
    {
        "question": "Which planet is closest to the Sun?",
        "choices": ["Venus", "Earth", "Mercury", "Mars"],
        "answer": 2,
    },
    {
        "question": "In Python, which keyword is used to define a function?",
        "choices": ["func", "define", "def", "function"],
        "answer": 2,
    },
    {
        "question": "What does DNA stand for?",
        "choices": [
            "Deoxyribonucleic acid",
            "Dinitrogen acid",
            "Dynamic neural algorithm",
            "Data network architecture",
        ],
        "answer": 0,
    },
    {
        "question": "Which of the following is a prime number?",
        "choices": ["4", "6", "9", "11"],
        "answer": 3,
    },
    {
        "question": "What is the boiling point of water at sea level in Celsius?",
        "choices": ["90", "100", "110", "120"],
        "answer": 1,
    },
]


def _format_mmlu_prompt(sample: dict) -> str:
    lines = [f"Question: {sample['question']}"]
    for i, c in enumerate(sample["choices"]):
        lines.append(f"  {chr(65 + i)}) {c}")
    lines.append("Answer:")
    return "\n".join(lines)


def _parse_mmlu_answer(text: str, num_choices: int) -> int | None:
    text = text.strip()
    for i in range(num_choices):
        letter = chr(65 + i)
        if text.startswith(letter) or text.startswith(f"({letter})"):
            return i
    match = re.search(r"[A-D]", text.upper())
    if match:
        return ord(match.group()) - ord("A")
    return None


@torch.inference_mode()
def eval_mmlu_mini(
    model: Any,
    tokenizer: Any,
    samples: list[dict] | None = None,
    max_new_tokens: int = 8,
) -> dict[str, float]:
    """Evaluate on built-in MMLU mini samples. Returns accuracy."""
    if samples is None:
        samples = MMLU_MINI_SAMPLES
    device = next(model.parameters()).device
    correct = 0
    total = len(samples)

    for sample in samples:
        prompt = _format_mmlu_prompt(sample)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
        new_ids = output[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=True)
        predicted = _parse_mmlu_answer(generated, len(sample["choices"]))
        if predicted == sample["answer"]:
            correct += 1

    return {"accuracy": correct / total if total > 0 else 0.0, "correct": correct, "total": total}


# ---------------------------------------------------------------------------
# KorQuAD-style QA evaluation (F1 / exact match on local data)
# ---------------------------------------------------------------------------

def _normalize_korean(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower()


def _compute_f1(prediction: str, reference: str) -> float:
    pred_tokens = _normalize_korean(prediction).split()
    ref_tokens = _normalize_korean(reference).split()
    if not ref_tokens:
        return 1.0 if not pred_tokens else 0.0
    common = set(pred_tokens) & set(ref_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
    recall = len(common) / len(ref_tokens)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def _exact_match(prediction: str, reference: str) -> bool:
    return _normalize_korean(prediction) == _normalize_korean(reference)


@torch.inference_mode()
def eval_korquad_style(
    model: Any,
    tokenizer: Any,
    qa_path: str | Path,
    max_samples: int = 50,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    """Evaluate on a JSON QA file with 'question' and 'answer'/'ideal_answer' fields."""
    with open(qa_path, encoding="utf-8") as f:
        data = json.load(f)

    device = next(model.parameters()).device
    f1_scores: list[float] = []
    em_scores: list[float] = []

    for item in data[:max_samples]:
        question = item.get("question", "")
        reference = item.get("ideal_answer") or item.get("answer", "")
        if not question or not reference:
            continue

        prompt = f"질문: {question}\n답변:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
        new_ids = output[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=True)

        f1_scores.append(_compute_f1(generated, reference))
        em_scores.append(1.0 if _exact_match(generated, reference) else 0.0)

    n = max(1, len(f1_scores))
    return {
        "f1": sum(f1_scores) / n,
        "exact_match": sum(em_scores) / n,
        "num_evaluated": len(f1_scores),
    }


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------

def run_quality_comparison(
    model_name: str,
    vanilla_model: Any,
    salad_model: Any,
    tokenizer: Any,
    eval_type: str = "mmlu",
    qa_path: str | Path | None = None,
    max_samples: int = 50,
) -> BenchmarkResult:
    """Run quality evaluation on both models and return comparison."""
    if eval_type == "mmlu":
        vanilla_metrics = eval_mmlu_mini(vanilla_model, tokenizer)
        salad_metrics = eval_mmlu_mini(salad_model, tokenizer)
        return BenchmarkResult(
            model_name=model_name,
            benchmark_type="mmlu_mini",
            metrics={
                "vanilla_accuracy": vanilla_metrics["accuracy"],
                "salad_accuracy": salad_metrics["accuracy"],
                "improvement": salad_metrics["accuracy"] - vanilla_metrics["accuracy"],
            },
        )
    elif eval_type == "korquad" and qa_path is not None:
        vanilla_metrics = eval_korquad_style(vanilla_model, tokenizer, qa_path, max_samples)
        salad_metrics = eval_korquad_style(salad_model, tokenizer, qa_path, max_samples)
        return BenchmarkResult(
            model_name=model_name,
            benchmark_type="korquad_style",
            metrics={
                "vanilla_f1": vanilla_metrics["f1"],
                "salad_f1": salad_metrics["f1"],
                "vanilla_em": vanilla_metrics["exact_match"],
                "salad_em": salad_metrics["exact_match"],
                "f1_improvement": salad_metrics["f1"] - vanilla_metrics["f1"],
            },
        )
    else:
        raise ValueError(f"Unknown eval_type: {eval_type}")
