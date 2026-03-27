"""Phase 2 benchmark runner: 5-model latency/memory/quality comparison.

Usage:
    python scripts/run_phase2_benchmark.py                    # all models
    python scripts/run_phase2_benchmark.py --models qwen phi  # specific models
    python scripts/run_phase2_benchmark.py --skip-quality     # skip MMLU/KorQuAD
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from salad_kit import SALADInjector
from salad_kit.benchmarks import (
    BenchmarkReporter,
    BenchmarkResult,
    measure_inject_time,
    run_latency_comparison,
    run_memory_comparison,
)
from salad_kit.benchmarks.eval_harness import eval_korquad_style, eval_mmlu_mini

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen": {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "dtype": torch.float32,
        "prompt": "What is SALAD Kit?",
    },
    "llama": {
        "name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "dtype": torch.float32,
        "prompt": "Explain recursive inference in one sentence.",
    },
    "gemma": {
        "name": "google/gemma-3-1b-pt",
        "dtype": torch.float32,
        "prompt": "How does convergence gating work?",
    },
    "mistral": {
        "name": "mistralai/Mistral-7B-Instruct-v0.3",
        "dtype": torch.float16,
        "prompt": "What is iterative refinement?",
    },
    "phi": {
        "name": "microsoft/phi-2",
        "dtype": torch.float32,
        "prompt": "Describe convergence in neural networks.",
    },
}

QA_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "qa_996.json"


def _load(spec: dict):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading {spec['name']} ({spec['dtype']}) ...")
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        spec["name"], torch_dtype=spec["dtype"], trust_remote_code=True,
    )
    return model, tokenizer


def _cleanup(*models):
    for m in models:
        del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_for_model(
    key: str,
    spec: dict,
    reporter: BenchmarkReporter,
    skip_quality: bool = False,
    max_iter: int = 5,
) -> None:
    print(f"\n{'='*60}")
    print(f"  Benchmarking: {key} ({spec['name']})")
    print(f"{'='*60}")

    try:
        vanilla_model, tokenizer = _load(spec)
    except Exception as e:
        print(f"  SKIP: Failed to load model: {e}")
        return

    salad_model = copy.deepcopy(vanilla_model)

    t0 = time.perf_counter()
    salad_model = SALADInjector.inject(salad_model, max_iter=max_iter, recursive=False)
    inject_time = time.perf_counter() - t0
    reporter.add(BenchmarkResult(
        model_name=key,
        benchmark_type="inject_time",
        metrics={"inject_time_sec": inject_time},
    ))
    print(f"  inject time: {inject_time:.2f}s")

    print("  Measuring latency ...")
    try:
        lat = run_latency_comparison(
            key, vanilla_model, salad_model, tokenizer, spec["prompt"], max_new_tokens=32,
        )
        reporter.add(lat)
        print(f"  latency overhead: {lat.metrics['overhead_pct']:.1f}%")
    except Exception as e:
        print(f"  latency FAILED: {e}")

    if torch.cuda.is_available():
        print("  Measuring VRAM ...")
        try:
            mem = run_memory_comparison(
                key, vanilla_model, salad_model, tokenizer, spec["prompt"], max_new_tokens=32,
            )
            reporter.add(mem)
            print(f"  VRAM overhead: {mem.metrics['overhead_pct']:.1f}%")
        except Exception as e:
            print(f"  memory FAILED: {e}")
    else:
        print("  VRAM measurement skipped (no CUDA)")

    if not skip_quality:
        print("  Running MMLU mini ...")
        try:
            v_mmlu = eval_mmlu_mini(vanilla_model, tokenizer)
            s_mmlu = eval_mmlu_mini(salad_model, tokenizer)
            reporter.add(BenchmarkResult(
                model_name=key,
                benchmark_type="mmlu_mini",
                metrics={
                    "vanilla_accuracy": v_mmlu["accuracy"],
                    "salad_accuracy": s_mmlu["accuracy"],
                    "improvement": s_mmlu["accuracy"] - v_mmlu["accuracy"],
                },
            ))
            print(f"  MMLU: vanilla={v_mmlu['accuracy']:.2f} salad={s_mmlu['accuracy']:.2f}")
        except Exception as e:
            print(f"  MMLU FAILED: {e}")

        if QA_DATA_PATH.exists():
            print("  Running KorQuAD-style eval ...")
            try:
                v_kq = eval_korquad_style(vanilla_model, tokenizer, QA_DATA_PATH, max_samples=30)
                s_kq = eval_korquad_style(salad_model, tokenizer, QA_DATA_PATH, max_samples=30)
                reporter.add(BenchmarkResult(
                    model_name=key,
                    benchmark_type="korquad_style",
                    metrics={
                        "vanilla_f1": v_kq["f1"],
                        "salad_f1": s_kq["f1"],
                        "f1_improvement": s_kq["f1"] - v_kq["f1"],
                    },
                ))
                print(f"  KorQuAD F1: vanilla={v_kq['f1']:.3f} salad={s_kq['f1']:.3f}")
            except Exception as e:
                print(f"  KorQuAD FAILED: {e}")

    _cleanup(vanilla_model, salad_model)


def generate_markdown_report(reporter: BenchmarkReporter) -> str:
    lines = [
        f"# SALAD Kit Phase 2 Benchmark Report",
        f"",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"",
        f"## Results",
        f"",
        reporter.summary_table(),
        f"",
        f"## RFP Target Compliance",
        f"",
        f"| Target | Threshold | Status |",
        f"|---|---|---|",
    ]

    for r in reporter.results:
        if r.benchmark_type == "latency":
            pct = r.metrics.get("overhead_pct", 999)
            status = "PASS" if pct <= 30 else "NEEDS WORK"
            lines.append(f"| {r.model_name} latency overhead | <=30% | {pct:.1f}% ({status}) |")
        elif r.benchmark_type == "memory":
            pct = r.metrics.get("overhead_pct", 999)
            status = "PASS" if pct <= 5 else "NEEDS WORK"
            lines.append(f"| {r.model_name} VRAM overhead | <=5% | {pct:.1f}% ({status}) |")
        elif r.benchmark_type == "inject_time":
            sec = r.metrics.get("inject_time_sec", 999)
            status = "PASS" if sec <= 30 else "NEEDS WORK"
            lines.append(f"| {r.model_name} inject time | <=30s | {sec:.1f}s ({status}) |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 benchmark runner")
    parser.add_argument("--models", nargs="*", default=None, help="Model keys to benchmark")
    parser.add_argument("--skip-quality", action="store_true", help="Skip MMLU/KorQuAD")
    parser.add_argument("--max-iter", type=int, default=5, help="Max convergence iterations")
    parser.add_argument("--output-dir", default="reports", help="Output directory")
    args = parser.parse_args()

    keys = args.models or list(MODEL_REGISTRY.keys())
    reporter = BenchmarkReporter(output_dir=args.output_dir)

    for key in keys:
        if key not in MODEL_REGISTRY:
            print(f"Unknown model key: {key}, skipping")
            continue
        run_for_model(key, MODEL_REGISTRY[key], reporter, args.skip_quality, args.max_iter)

    json_path = reporter.save_json("phase2_benchmark_results.json")
    print(f"\nJSON results saved to: {json_path}")

    md_report = generate_markdown_report(reporter)
    md_path = Path(args.output_dir) / "phase2_benchmark.md"
    md_path.write_text(md_report, encoding="utf-8")
    print(f"Markdown report saved to: {md_path}")

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(reporter.summary_table())


if __name__ == "__main__":
    main()
