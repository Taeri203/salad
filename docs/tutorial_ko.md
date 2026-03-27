# SALAD Kit — 빠른 시작 튜토리얼

## 설치

```bash
pip install -e ".[dev,full]"
```

## 1. 기본 주입 (3줄)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from salad_kit import SALADInjector

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# SALAD 주입 — 끝!
model = SALADInjector.inject(model)

# 평소처럼 생성
inputs = tokenizer("AI란 무엇인가?", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## 2. 정밀도 설정 (양자화 모델)

```python
model = SALADInjector.inject(model, precision="fp16")
```

지원 값: `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"int4"`.

사전 양자화 모델(GPTQ/AWQ/bitsandbytes)의 경우, SALAD Kit이 양자화 방식을 자동 감지하고 게이트 파라미터는 fp32로 유지합니다.

## 3. 게이트 학습

```python
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:500]")
dataset = dataset.map(lambda x: tokenizer(x["text"], truncation=True, max_length=128))

result = SALADInjector.train_gates(model, dataset, epochs=1, lr=1e-4)
print(f"최종 손실: {result['final_loss']:.4f}")
```

## 4. 자기 대전(Self-Play) 학습

```python
from salad_kit import SelfPlayTrainer, SelfPlayConfig

config = SelfPlayConfig(rounds=5, questions_per_round=10)
trainer = SelfPlayTrainer(model, tokenizer, config)

questions = ["딥러닝이란?", "어텐션 메커니즘을 설명해주세요."]
results = trainer.self_play_round(questions)

for r in results:
    print(f"Q: {r['question']}")
    print(f"  최고 반복: {r['best'].iter_count:.1f}")
    print(f"  최악 반복: {r['worst'].iter_count:.1f}")
```

## 5. 수렴 시각화

```python
import torch
from salad_kit.visualization import (
    collect_convergence_stats,
    plot_layer_iterations,
    plot_delta_curve,
)

inputs = tokenizer("안녕하세요", return_tensors="pt")
with torch.no_grad():
    model(**inputs)

stats = collect_convergence_stats(model)
plot_layer_iterations(stats, save_path="layer_iters.png")
plot_delta_curve(stats, save_path="delta_curve.png")
```

## 6. 벤치마크 실행

```bash
python scripts/run_phase2_benchmark.py
```

5개 지원 모델 패밀리에 대해 레이턴시, VRAM, 주입 시간, MMLU 정확도, KorQuAD F1/EM을 측정합니다.

## 7. 테스트 실행

```bash
# 단위 테스트만
python -m pytest tests/ -m "not integration" -v

# 커버리지 포함
python -m pytest tests/ -m "not integration" --cov=salad_kit --cov-report=term-missing

# 전체 CI (ruff 린트 포함)
python scripts/ci.py
```

## 지원 모델

| 패밀리 | 예시 모델 |
|---|---|
| Qwen | `Qwen/Qwen2.5-0.5B` |
| Llama | `meta-llama/Llama-3.2-1B` |
| Gemma | `google/gemma-3-1b-pt` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |
| Phi | `microsoft/phi-2` |
