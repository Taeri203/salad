"""SALAD Kit 속도 진단: vanilla vs SALAD, fp32 vs fp16."""
import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from salad_kit import SALADInjector

MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "지구는 왜 둥근가요?"
MAX_NEW = 50

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
messages = [{"role": "user", "content": PROMPT}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
)


def bench(label, model, runs=3):
    dev = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt").to(dev)
    in_len = inputs["input_ids"].shape[1]

    # warmup
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10, do_sample=False)

    times = []
    out_tokens = 0
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        out_tokens = out.shape[1] - in_len

    avg = sum(times) / len(times)
    tps = out_tokens / avg
    vram = torch.cuda.max_memory_allocated() / 1024**2

    answer = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()

    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    print(f"  평균 시간   : {avg:.2f}s  ({runs}회 평균)")
    print(f"  토큰/초     : {tps:.1f} tok/s")
    print(f"  출력 토큰   : {out_tokens}")
    print(f"  Peak VRAM   : {vram:.0f} MB")

    mean_iter = getattr(model, "_salad_last_mean_iter", None)
    score = getattr(model, "_salad_last_convergence_score", None)
    if mean_iter is not None:
        print(f"  Mean iter   : {mean_iter:.2f}")
        print(f"  Conv. score : {score:.4f}")

    preview = answer[:120].replace("\n", " ")
    print(f"  답변 미리보기: {preview}")
    return avg, tps


print(f"모델: {MODEL}")
print(f"프롬프트: {PROMPT}")
print(f"생성 토큰: {MAX_NEW}")
print(f"GPU: {torch.cuda.get_device_name()}")

# --- 1) Vanilla fp32 ---
model_fp32 = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float32, trust_remote_code=True,
).to("cuda")
t_vanilla32, tps_vanilla32 = bench("Vanilla fp32", model_fp32)

# --- 2) SALAD fp32 ---
model_salad32 = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float32, trust_remote_code=True,
).to("cuda")
model_salad32 = SALADInjector.inject(
    model_salad32, convergence_threshold=0.05, max_iter=5, recursive=False,
)
t_salad32, tps_salad32 = bench("SALAD fp32 (max_iter=5, thr=0.05)", model_salad32)

del model_fp32, model_salad32
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# --- 3) Vanilla fp16 ---
model_fp16 = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, trust_remote_code=True,
).to("cuda")
t_vanilla16, tps_vanilla16 = bench("Vanilla fp16", model_fp16)

# --- 4) SALAD fp16 ---
model_salad16 = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, trust_remote_code=True,
).to("cuda")
model_salad16 = SALADInjector.inject(
    model_salad16, convergence_threshold=0.05, max_iter=5,
    recursive=False, precision="fp16",
)
t_salad16, tps_salad16 = bench("SALAD fp16 (max_iter=5, thr=0.05)", model_salad16)

# --- 5) SALAD fp16 tight (빠른 설정) ---
del model_salad16
torch.cuda.empty_cache()
model_fast = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, trust_remote_code=True,
).to("cuda")
model_fast = SALADInjector.inject(
    model_fast, convergence_threshold=0.10, max_iter=3,
    recursive=False, precision="fp16",
)
t_fast, tps_fast = bench("SALAD fp16 FAST (max_iter=3, thr=0.10)", model_fast)

print(f"\n{'='*60}")
print(f"  종합 비교")
print(f"{'='*60}")
print(f"  {'설정':<40} {'시간':>7} {'tok/s':>7} {'오버헤드':>8}")
print(f"  {'─'*62}")
print(f"  {'Vanilla fp32':<40} {t_vanilla32:>6.2f}s {tps_vanilla32:>6.1f} {'기준':>8}")
print(f"  {'SALAD fp32 (iter=5)':<40} {t_salad32:>6.2f}s {tps_salad32:>6.1f} {(t_salad32/t_vanilla32-1)*100:>+7.0f}%")
print(f"  {'Vanilla fp16':<40} {t_vanilla16:>6.2f}s {tps_vanilla16:>6.1f} {(t_vanilla16/t_vanilla32-1)*100:>+7.0f}%")
print(f"  {'SALAD fp16 (iter=5)':<40} {t_salad16:>6.2f}s {tps_salad16:>6.1f} {(t_salad16/t_vanilla16-1)*100:>+7.0f}%")
print(f"  {'SALAD fp16 FAST (iter=3, thr=0.10)':<40} {t_fast:>6.2f}s {tps_fast:>6.1f} {(t_fast/t_vanilla16-1)*100:>+7.0f}%")
