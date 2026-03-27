# SALAD Kit — Quick Start Tutorial

## Installation

```bash
pip install -e ".[dev,full]"
```

## 1. Basic Injection (3 Lines)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from salad_kit import SALADInjector

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# Inject SALAD — that's it!
model = SALADInjector.inject(model)

# Generate as usual
inputs = tokenizer("What is AI?", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## 2. Using Precision (Quantized Models)

```python
model = SALADInjector.inject(model, precision="fp16")
```

Supported values: `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"int4"`.

For pre-quantized models (GPTQ/AWQ/bitsandbytes), SALAD Kit automatically detects the quantization scheme and keeps gate parameters in fp32.

## 3. Gate Training

```python
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:500]")
dataset = dataset.map(lambda x: tokenizer(x["text"], truncation=True, max_length=128))

result = SALADInjector.train_gates(model, dataset, epochs=1, lr=1e-4)
print(f"Final loss: {result['final_loss']:.4f}")
```

## 4. Self-Play Training

```python
from salad_kit import SelfPlayTrainer, SelfPlayConfig

config = SelfPlayConfig(rounds=5, questions_per_round=10)
trainer = SelfPlayTrainer(model, tokenizer, config)

questions = ["What is deep learning?", "Explain attention mechanism."]
results = trainer.self_play_round(questions)

for r in results:
    print(f"Q: {r['question']}")
    print(f"  Best iter: {r['best'].iter_count:.1f}")
    print(f"  Worst iter: {r['worst'].iter_count:.1f}")
```

## 5. Visualizing Convergence

```python
import torch
from salad_kit.visualization import (
    collect_convergence_stats,
    plot_layer_iterations,
    plot_delta_curve,
)

inputs = tokenizer("Hello world", return_tensors="pt")
with torch.no_grad():
    model(**inputs)

stats = collect_convergence_stats(model)
plot_layer_iterations(stats, save_path="layer_iters.png")
plot_delta_curve(stats, save_path="delta_curve.png")
```

## 6. Running Benchmarks

```python
python scripts/run_phase2_benchmark.py
```

This measures latency, VRAM, inject time, MMLU accuracy, and KorQuAD F1/EM across all 5 supported model families.

## 7. Running Tests

```bash
# Unit tests only
python -m pytest tests/ -m "not integration" -v

# With coverage
python -m pytest tests/ -m "not integration" --cov=salad_kit --cov-report=term-missing

# Full CI (includes ruff lint)
python scripts/ci.py
```

## Supported Models

| Family | Example Model |
|---|---|
| Qwen | `Qwen/Qwen2.5-0.5B` |
| Llama | `meta-llama/Llama-3.2-1B` |
| Gemma | `google/gemma-3-1b-pt` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |
| Phi | `microsoft/phi-2` |
