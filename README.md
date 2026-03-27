# SALAD Kit

**Superposition Adaptive Learning Architecture for Devices**

> 어떤 AI 모델이든, 깊이 생각하게 만드는 기술

---

## Overview

SALAD Kit은 **모델-독립적 수렴·재귀 추론 엔진**입니다. 어떤 HuggingFace CausalLM이든 3줄의 코드로 ConvergenceGate를 주입하여, 수렴 기반 반복 추론과 무한재귀 자기개선을 활성화합니다.

```python
from transformers import AutoModelForCausalLM
from salad_kit import SALADInjector

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = SALADInjector.inject(model, recursive=True)
# model.generate() 그대로 사용 — 내부에서 수렴까지 반복 추론
```

## Installation

```bash
# 패키지 설치 (editable)
pip install -e ".[dev]"

# 또는 의존성만 설치
pip install -r requirements.txt
```

## Quick Start

### 추론 예제

```bash
python examples/salad_kit_qwen_example.py --model Qwen/Qwen2.5-0.5B-Instruct
python examples/salad_kit_qwen_example.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

### Gate 학습

```python
from salad_kit import SALADInjector

# 모델 주입 후
SALADInjector.train_gates(model, dataset=your_dataset, epochs=10, lr=1e-4)
```

## Testing

```bash
# 단위 테스트 (빠름, 더미 모델)
pytest tests/ -m "not integration" -v

# 통합 테스트 (실모델 다운로드 필요)
pytest tests/integration/ -m integration -v --timeout=300
```

## Package Structure

```
salad_kit/
  __init__.py          Public API
  injector.py          SALADInjector — 3줄 적용 메인 클래스
  gates.py             ConvergenceGate — 미분 가능 수렴 판정기
  recursive.py         RecursiveWrapper — 무한재귀 추론 래퍼
  trainer.py           Gate 전용 학습 루프 (베이스 frozen)
  detector.py          모델 구조 자동 탐지 (Qwen/Llama/Gemma/Phi 등)
  quantization.py      양자화 감지 및 호환성 (GPTQ/AWQ/bnb)
  self_play.py         수렴 기반 Self-Play 학습
  visualization.py     수렴 시각화 (히트맵, 바차트, 델타 곡선)
  utils.py             디바이스/양자화 유틸리티
  benchmarks/          수렴 속도·품질 벤치마크
tests/
  test_detector.py     모델 탐지 단위 테스트
  test_injector.py     주입/수렴 단위 테스트
  test_recursive.py    재귀 추론 단위 테스트
  test_trainer.py      Gate 학습 단위 테스트
  test_gates.py        ConvergenceGate 직접 테스트
  test_utils.py        유틸리티 단위 테스트
  test_quantization.py 양자화 모듈 테스트
  test_self_play.py    Self-Play 스모크 테스트
  test_visualization.py 시각화 스모크 테스트
  integration/         실모델 통합 검증 (Qwen, Llama, Gemma, Mistral, Phi)
examples/
  salad_kit_qwen_example.py     다중 모델 추론 예제
  visualize_convergence.py      수렴 시각화 예제
scripts/
  run_phase2_benchmark.py       5종 모델 일괄 벤치마크
  ci.py                         로컬 CI (ruff lint + test + coverage)
docs/                           API 문서 및 튜토리얼
reports/                        벤치마크 결과 (JSON + Markdown)
```

## Supported Model Families

| Family | model_type | Layer Path | Status |
|---|---|---|---|
| Qwen 2/3 | `qwen2` | `model.layers` | Verified |
| Llama 2/3 | `llama` | `model.layers` | Verified |
| Gemma 2/3 | `gemma3` | `model.layers` | Verified |
| Mistral | `mistral` | `model.layers` | Verified |
| Phi 2/3 | `phi` | `model.layers` | Verified |
| Others | fallback | auto-detect | Best-effort |

## Benchmarks

### 실행 방법

```bash
# 전체 5종 모델 벤치마크
python scripts/run_phase2_benchmark.py

# 특정 모델만
python scripts/run_phase2_benchmark.py --models qwen llama

# 품질 평가 생략 (속도/메모리만)
python scripts/run_phase2_benchmark.py --skip-quality
```

### 측정 항목

| 항목 | RFP 목표 | 도구 |
|---|---|---|
| Latency overhead | 30% 이하 | `benchmarks/latency_benchmark.py` |
| VRAM overhead | 5% 이하 | `benchmarks/memory_benchmark.py` |
| inject() time | 30초 이내 | `benchmarks/inject_time_benchmark.py` |
| MMLU accuracy | 향상 | `benchmarks/eval_harness.py` |
| KorQuAD F1 | 향상 | `benchmarks/eval_harness.py` |

결과는 `reports/phase2_benchmark.md`와 `reports/phase2_benchmark_results.json`에 저장됩니다.

## Quantization Support

GPTQ, AWQ, bitsandbytes(int4/int8) 양자화 모델을 자동 감지합니다. 게이트 파라미터는 항상 fp32로 유지합니다.

```python
model = SALADInjector.inject(model, precision="int8")
```

## Self-Play Training

수렴 반복 횟수를 품질 신호로 활용하는 자기 대전 학습:

```python
from salad_kit import SelfPlayTrainer, SelfPlayConfig

trainer = SelfPlayTrainer(model, tokenizer, SelfPlayConfig(rounds=10))
summary = run_self_play(model, tokenizer, questions)
```

자세한 가이드: [docs/self_play_guide.md](docs/self_play_guide.md)

## Visualization

수렴 과정을 시각적으로 분석합니다:

```bash
python examples/visualize_convergence.py --model Qwen/Qwen2.5-0.5B
```

## Documentation

| 문서 | 링크 |
|---|---|
| API Reference (EN) | [docs/api_reference.md](docs/api_reference.md) |
| API 레퍼런스 (KO) | [docs/api_reference_ko.md](docs/api_reference_ko.md) |
| Tutorial (EN) | [docs/tutorial.md](docs/tutorial.md) |
| 튜토리얼 (KO) | [docs/tutorial_ko.md](docs/tutorial_ko.md) |
| Self-Play Guide | [docs/self_play_guide.md](docs/self_play_guide.md) |

---

## Legacy: SALAD v3.0 (자체 모델)

기존 SALAD v3.0 자체 모델 코드는 `salad/` 디렉토리에 유지됩니다.

```bash
# Phase 1: 가설 검증
python experiments/phase1_verify.py

# Phase 2: 과적합 테스트
python experiments/phase2_overfit.py --device cuda
```

## Hardware

- 학습: RTX 3090/4090 (24GB VRAM)
- 추론: RTX 3090+, 목표 1~3초/응답
- 온디바이스 목표: 4B 모델 + SALAD Kit, 8GB RAM

## License

Apache 2.0
