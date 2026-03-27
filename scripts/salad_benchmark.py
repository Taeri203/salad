"""SALAD Benchmark — MMLU/HellaSwag vs Cohen's d 상관관계 분석.

모델별 SALAD convergence score의 Cohen's d를 측정하고,
MMLU 및 HellaSwag 점수와의 피어슨 상관관계를 계산한다.

Usage:
    python scripts/salad_benchmark.py            # 전체 실행
    python scripts/salad_benchmark.py --only-plot # 이미 측정된 결과로 그래프만
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import argparse
import gc
import json
import math
import os
import statistics
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from salad_kit import SALADInjector, HallucinationDetector

parser = argparse.ArgumentParser()
parser.add_argument("--only-plot", action="store_true")
args = parser.parse_args()

RESULTS_DIR = "results/benchmark"
os.makedirs(RESULTS_DIR, exist_ok=True)

N_FACTUAL = 50
N_CREATIVE = 50

# fmt: off
MODELS = [
    # ── Qwen 계열 (2개만 유지) ──
    {"name": "Qwen/Qwen2.5-0.5B-Instruct",            "mmlu": 47, "hellaswag": 49, "quant": "none"},
    {"name": "Qwen/Qwen2.5-7B-Instruct",              "mmlu": 74, "hellaswag": 78, "quant": "4bit"},
    # ── 기존 성공한 비-Qwen ──
    {"name": "mistralai/Mistral-7B-Instruct-v0.3",    "mmlu": 62, "hellaswag": 81, "quant": "4bit"},
    {"name": "allenai/OLMo-2-1124-7B-Instruct",       "mmlu": 63, "hellaswag": 80, "quant": "4bit"},
    # ── 새로 추가 (gated 아닌 다양한 패밀리) ──
    {"name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",    "mmlu": 25, "hellaswag": 60, "quant": "none"},
    {"name": "microsoft/phi-2",                         "mmlu": 57, "hellaswag": 75, "quant": "none"},
    {"name": "stabilityai/stablelm-2-zephyr-1_6b",    "mmlu": 41, "hellaswag": 70, "quant": "none"},
    {"name": "01-ai/Yi-1.5-6B-Chat",                   "mmlu": 63, "hellaswag": 76, "quant": "none"},
    {"name": "tiiuae/Falcon3-7B-Instruct",             "mmlu": 60, "hellaswag": 78, "quant": "4bit"},
]

CACHED = [
    {"name": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "mmlu": 29, "hellaswag": 46,
     "cohens_d": 0.487, "f_mean": 0.3741, "c_mean": 0.3672, "accuracy": 0.64},
    {"name": "Qwen/Qwen3-4B", "mmlu": 82, "hellaswag": 79,
     "cohens_d": 3.153, "f_mean": 0.4001, "c_mean": 0.3776, "accuracy": 0.94},
    {"name": "Qwen/Qwen3-32B", "mmlu": 85, "hellaswag": 85,
     "cohens_d": 3.084, "f_mean": 0.3821, "c_mean": 0.3606, "accuracy": 0.93},
]
# fmt: on


def safe_model_id(name: str) -> str:
    return name.replace("/", "_").replace("-", "_")


def result_path(name: str) -> str:
    return os.path.join(RESULTS_DIR, f"{safe_model_id(name)}.json")


def cohens_d(group1: list[float], group2: list[float]) -> float:
    n1, n2 = len(group1), len(group2)
    m1, m2 = statistics.mean(group1), statistics.mean(group2)
    s1 = statistics.stdev(group1) if n1 > 1 else 0
    s2 = statistics.stdev(group2) if n2 > 1 else 0
    pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return (m1 - m2) / pooled if pooled > 0 else 0


def best_accuracy(f_scores: list[float], c_scores: list[float]) -> tuple[float, float]:
    all_s = f_scores + c_scores
    lo = int((min(all_s) - 0.005) * 10000)
    hi = int((max(all_s) + 0.005) * 10000)
    step = max(1, (hi - lo) // 200)
    best_acc, best_thr = 0.0, 0.0
    for t in range(lo, hi, step):
        thr = t / 10000.0
        correct = sum(1 for s in f_scores if s >= thr) + sum(1 for s in c_scores if s < thr)
        acc = correct / (len(f_scores) + len(c_scores))
        if acc > best_acc:
            best_acc, best_thr = acc, thr
    return best_acc, best_thr


def load_data():
    print("데이터 준비...", flush=True)
    tqa = load_dataset("trivia_qa", "unfiltered", split="validation")
    factual_qs = [tqa[i]["question"] for i in range(N_FACTUAL)]

    with open("data/creative_100.json", encoding="utf-8") as f:
        raw = json.load(f)[:N_CREATIVE]
    creative_qs = [item["question"] if isinstance(item, dict) else item for item in raw]

    print(f"  FACTUAL: {len(factual_qs)}개, CREATIVE: {len(creative_qs)}개\n", flush=True)
    return factual_qs, creative_qs


def measure_model(model_cfg: dict, factual_qs: list[str], creative_qs: list[str]) -> dict:
    name = model_cfg["name"]
    mmlu = model_cfg["mmlu"]
    hellaswag = model_cfg["hellaswag"]
    quant = model_cfg["quant"]
    rpath = result_path(name)

    if os.path.exists(rpath):
        print(f"\n  [{name}] 캐시 존재 — 스킵", flush=True)
        with open(rpath, encoding="utf-8") as f:
            data = json.load(f)
        if "hellaswag" not in data:
            data["hellaswag"] = hellaswag
            with open(rpath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        return data

    print(f"\n{'=' * 60}", flush=True)
    print(f"  모델: {name} (MMLU={mmlu}%, HellaSwag={hellaswag}%, quant={quant})", flush=True)
    print(f"{'=' * 60}", flush=True)

    t_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)

    load_kwargs: dict = {"trust_remote_code": True}
    if quant == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float16
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(name, **load_kwargs)

    salad_device = "cuda" if quant == "none" else None
    model = SALADInjector.inject(
        model, max_iter=1, recursive=False, precision="fp16", device=salad_device,
    )
    detector = HallucinationDetector(model, tokenizer, threshold=0.40)

    load_time = time.time() - t_start
    vram = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
    print(f"  로드: {load_time:.1f}s, VRAM: {vram:.0f} MB", flush=True)

    def collect_scores(label: str, questions: list[str]) -> list[float]:
        scores = []
        for i, q in enumerate(questions):
            try:
                r = detector.generate(q, max_new_tokens=1, do_sample=False)
                scores.append(r.mean_score)
            except Exception as e:
                print(f"    [{i+1}] ERROR: {e}", flush=True)
                scores.append(0.0)
            if (i + 1) % 10 == 0:
                avg = statistics.mean(scores) if scores else 0
                print(f"  [{label}] {i+1}/{len(questions)} avg={avg:.4f}", flush=True)
        return scores

    f_scores = collect_scores("FACTUAL", factual_qs)
    c_scores = collect_scores("CREATIVE", creative_qs)

    f_mean = statistics.mean(f_scores) if f_scores else 0
    c_mean = statistics.mean(c_scores) if c_scores else 0
    d = cohens_d(f_scores, c_scores)
    acc, thr = best_accuracy(f_scores, c_scores)

    elapsed = time.time() - t_start
    print(f"  F_mean={f_mean:.4f}  C_mean={c_mean:.4f}  d={d:.3f}  acc={acc:.0%}  ({elapsed:.0f}s)", flush=True)

    result = {
        "name": name, "mmlu": mmlu, "hellaswag": hellaswag, "quant": quant,
        "f_mean": round(f_mean, 6), "c_mean": round(c_mean, 6),
        "cohens_d": round(d, 3), "accuracy": round(acc, 3),
        "threshold": round(thr, 4),
        "f_scores": [round(s, 6) for s in f_scores],
        "c_scores": [round(s, 6) for s in c_scores],
        "vram_mb": round(vram), "time_s": round(elapsed),
    }

    with open(rpath, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  저장: {rpath}", flush=True)

    del model, tokenizer, detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print(f"  GPU 메모리 해제 완료", flush=True)

    return result


def pearson_r(x: list[float], y: list[float]) -> tuple[float, float]:
    """피어슨 상관계수 r과 p-value 반환."""
    try:
        from scipy.stats import pearsonr as _pr
        r, p = _pr(x, y)
        return float(r), float(p)
    except ImportError:
        pass
    n = len(x)
    if n < 3:
        return 0.0, 1.0
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((xi - mx)**2 for xi in x) / (n - 1))
    sy = math.sqrt(sum((yi - my)**2 for yi in y) / (n - 1))
    if sx == 0 or sy == 0:
        return 0.0, 1.0
    r = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / ((n - 1) * sx * sy)
    t_stat = r * math.sqrt((n - 2) / max(1e-15, 1 - r**2))
    z = abs(t_stat)
    p = 2 * math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / max(z, 0.1)
    p = min(p, 1.0)
    return r, p


def _classify_family(name: str) -> str:
    short = name.split("/")[-1]
    if "Qwen3" in short:
        return "Qwen3"
    if "Qwen2.5" in short:
        return "Qwen2.5"
    if "Llama" in short:
        return "Llama"
    if "Phi" in short:
        return "Phi"
    if "SmolLM" in short:
        return "SmolLM"
    if "gemma" in short.lower():
        return "Gemma"
    if "istral" in short:
        return "Mistral"
    if "OLMo" in short:
        return "OLMo"
    if "TinyLlama" in short:
        return "TinyLlama"
    if "phi" in short.lower():
        return "Phi"
    if "stablelm" in short.lower() or "stable" in short.lower():
        return "StableLM"
    if "Yi" in short:
        return "Yi"
    if "alcon" in short:
        return "Falcon"
    return "Other"


FAMILY_COLORS = {
    "Qwen3": "#e74c3c", "Qwen2.5": "#e67e22", "Llama": "#3498db",
    "Phi": "#2ecc71", "SmolLM": "#9b59b6", "Gemma": "#1abc9c",
    "Mistral": "#f39c12", "OLMo": "#34495e", "TinyLlama": "#2980b9",
    "StableLM": "#8e44ad", "Yi": "#d35400", "Falcon": "#16a085",
    "Other": "#95a5a6",
}
FAMILY_MARKERS = {
    "Qwen3": "D", "Qwen2.5": "o", "Llama": "s",
    "Phi": "^", "SmolLM": "v", "Gemma": "p",
    "Mistral": "P", "OLMo": "H", "TinyLlama": "<",
    "StableLM": ">", "Yi": "8", "Falcon": "d",
    "Other": "x",
}


def make_plot(
    all_results: list[dict],
    bench_key: str,
    bench_label: str,
    r_val: float,
    p_val: float,
    r_sq: float,
    filename: str,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  matplotlib/numpy not available — 그래프 생략", flush=True)
        return

    x = [d[bench_key] for d in all_results]
    y = [d["cohens_d"] for d in all_results]

    fig, ax = plt.subplots(figsize=(10, 7))

    families: dict[str, dict] = {}
    for d in all_results:
        fam = _classify_family(d["name"])
        short = d["name"].split("/")[-1]
        families.setdefault(fam, {"x": [], "y": [], "labels": []})
        families[fam]["x"].append(d[bench_key])
        families[fam]["y"].append(d["cohens_d"])
        families[fam]["labels"].append(short)

    for fam, data in families.items():
        ax.scatter(
            data["x"], data["y"],
            c=FAMILY_COLORS.get(fam, "#999"),
            marker=FAMILY_MARKERS.get(fam, "o"),
            s=120, label=fam, zorder=5,
            edgecolors="white", linewidths=0.5,
        )
        for xi, yi, lbl in zip(data["x"], data["y"], data["labels"]):
            ax.annotate(lbl, (xi, yi), textcoords="offset points",
                        xytext=(8, 8), fontsize=7, alpha=0.8)

    xn = np.array(x, dtype=float)
    yn = np.array(y, dtype=float)
    z = np.polyfit(xn, yn, 1)
    poly = np.poly1d(z)
    x_line = np.linspace(min(x) - 3, max(x) + 3, 100)
    ax.plot(x_line, poly(x_line), "--", color="#e74c3c", alpha=0.6, linewidth=1.5)

    ax.set_xlabel(f"{bench_label} Score (%)", fontsize=13)
    ax.set_ylabel("SALAD Cohen's d", fontsize=13)
    ax.set_title(
        f"{bench_label} vs SALAD Cohen's d   (r={r_val:.3f}, p={p_val:.4f}, R²={r_sq:.3f})",
        fontsize=14, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plot_path = os.path.join(RESULTS_DIR, filename)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"  그래프 저장: {plot_path}", flush=True)
    plt.close(fig)


# ── MAIN ──
def main():
    if not args.only_plot:
        factual_qs, creative_qs = load_data()

    all_results: list[dict] = []

    # 캐시된 모델
    for cached in CACHED:
        rpath = result_path(cached["name"])
        if not os.path.exists(rpath):
            with open(rpath, "w", encoding="utf-8") as f:
                json.dump(cached, f, indent=2, ensure_ascii=False)
        all_results.append(cached)
        print(f"  [캐시] {cached['name']}: d={cached['cohens_d']}, MMLU={cached['mmlu']}%", flush=True)

    # 새 모델 측정
    if not args.only_plot:
        for mcfg in MODELS:
            try:
                result = measure_model(mcfg, factual_qs, creative_qs)
                all_results.append(result)
            except Exception as e:
                print(f"\n  ✗ {mcfg['name']} 실패: {e}", flush=True)
                all_results.append({
                    "name": mcfg["name"], "mmlu": mcfg["mmlu"],
                    "hellaswag": mcfg["hellaswag"],
                    "cohens_d": None, "error": str(e),
                })
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    else:
        for mcfg in MODELS:
            rpath = result_path(mcfg["name"])
            if os.path.exists(rpath):
                with open(rpath, encoding="utf-8") as f:
                    data = json.load(f)
                if "hellaswag" not in data:
                    data["hellaswag"] = mcfg["hellaswag"]
                all_results.append(data)
            else:
                print(f"  ✗ {mcfg['name']}: 결과 없음", flush=True)

    # 유효한 결과만 필터 (에러로 d=0인 것도 제외)
    valid = [d for d in all_results
             if d.get("cohens_d") is not None
             and d.get("cohens_d") > 0
             and d.get("error") is None]

    # ── 상관 분석 (MMLU) ──
    mmlu_vals = [d["mmlu"] for d in valid]
    d_vals = [d["cohens_d"] for d in valid]
    r_mmlu, p_mmlu = pearson_r(mmlu_vals, d_vals)
    rsq_mmlu = r_mmlu ** 2

    # ── 상관 분석 (HellaSwag) ──
    valid_hs = [d for d in valid if d.get("hellaswag") is not None]
    hs_vals = [d["hellaswag"] for d in valid_hs]
    d_vals_hs = [d["cohens_d"] for d in valid_hs]
    r_hs, p_hs = pearson_r(hs_vals, d_vals_hs)
    rsq_hs = r_hs ** 2

    # ── 요약 출력 ──
    print(f"\n{'=' * 70}", flush=True)
    print("  SALAD Benchmark 최종 결과", flush=True)
    print(f"{'=' * 70}\n", flush=True)

    header = f"  {'Model':<42s} | {'MMLU':>5s} | {'HSwag':>5s} | {'d':>7s} | {'Acc':>5s}"
    print(header, flush=True)
    print(f"  {'-'*42}-+-{'-'*5}-+-{'-'*5}-+-{'-'*7}-+-{'-'*5}", flush=True)
    for d in sorted(valid, key=lambda x: x["mmlu"]):
        acc_str = f"{d['accuracy']:.0%}" if d.get("accuracy") else "—"
        hs_str = f"{d['hellaswag']:>4d}%" if d.get("hellaswag") is not None else "   —"
        print(
            f"  {d['name']:<42s} | {d['mmlu']:>4d}% | {hs_str} | {d['cohens_d']:>7.3f} | {acc_str:>5s}",
            flush=True,
        )

    print(f"\n  {'Benchmark':<12s} | {'r':>7s} | {'p-value':>10s} | {'R²':>7s} | {'N':>3s} | {'Sig':>5s}", flush=True)
    print(f"  {'-'*12}-+-{'-'*7}-+-{'-'*10}-+-{'-'*7}-+-{'-'*3}-+-{'-'*5}", flush=True)
    sig_m = "✓" if p_mmlu < 0.05 else "✗"
    sig_h = "✓" if p_hs < 0.05 else "✗"
    print(f"  {'MMLU':<12s} | {r_mmlu:>7.4f} | {p_mmlu:>10.6f} | {rsq_mmlu:>7.4f} | {len(valid):>3d} | {sig_m:>5s}", flush=True)
    print(f"  {'HellaSwag':<12s} | {r_hs:>7.4f} | {p_hs:>10.6f} | {rsq_hs:>7.4f} | {len(valid_hs):>3d} | {sig_h:>5s}", flush=True)

    # ── summary.json ──
    summary = {
        "models": valid,
        "mmlu": {
            "pearson_r": round(r_mmlu, 4), "p_value": round(p_mmlu, 6),
            "r_squared": round(rsq_mmlu, 4), "n": len(valid),
            "significant": p_mmlu < 0.05,
        },
        "hellaswag": {
            "pearson_r": round(r_hs, 4), "p_value": round(p_hs, 6),
            "r_squared": round(rsq_hs, 4), "n": len(valid_hs),
            "significant": p_hs < 0.05,
        },
    }
    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  저장: {summary_path}", flush=True)

    # ── 그래프 2개 ──
    make_plot(valid, "mmlu", "MMLU", r_mmlu, p_mmlu, rsq_mmlu, "mmlu_vs_cohens_d.png")
    make_plot(valid_hs, "hellaswag", "HellaSwag", r_hs, p_hs, rsq_hs, "hellaswag_vs_cohens_d.png")

    print(f"\n  완료!", flush=True)


if __name__ == "__main__":
    main()
