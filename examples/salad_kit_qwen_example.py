"""Minimal usage example for SALAD Kit with HuggingFace models.

Usage:
    python examples/salad_kit_qwen_example.py
    python examples/salad_kit_qwen_example.py --model Qwen/Qwen2.5-0.5B-Instruct
    python examples/salad_kit_qwen_example.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

from __future__ import annotations

import argparse
import sys

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from salad_kit import SALADInjector


def main(model_name: str, prompt: str, device: str, max_iter: int, max_recursion: int) -> None:
    print(f"Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, trust_remote_code=True,
    )

    print("Injecting SALAD Kit ...")
    model = SALADInjector.inject(
        model,
        convergence_threshold=0.01,
        max_iter=max_iter,
        recursive=max_recursion > 0,
        max_recursion=max(max_recursion, 1),
        device=device if torch.cuda.is_available() and device == "cuda" else None,
    )

    dev = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(dev)

    print("Generating ...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64)

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n--- Result ---\n{result}")
    print(f"\nConvergence score : {model._salad_last_convergence_score:.6f}")
    print(f"Mean iterations   : {model._salad_last_mean_iter:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SALAD Kit example")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="SALAD Kit의 핵심 아이디어를 한 문장으로 설명해줘.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-iter", type=int, default=8)
    parser.add_argument("--max-recursion", type=int, default=3)
    args = parser.parse_args()
    main(args.model, args.prompt, args.device, args.max_iter, args.max_recursion)
