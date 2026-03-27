# SALAD Kit — API 레퍼런스

> **버전 0.1.0** | Superposition Adaptive Learning Architecture for Devices

---

## `salad_kit.SALADInjector`

핵심 진입점. HuggingFace `CausalLM`에 수렴 게이트와 재귀 추론을 주입합니다.

### `SALADInjector.inject(model, **kwargs) -> nn.Module`

| 파라미터 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `model` | `nn.Module` | *(필수)* | HuggingFace CausalLM 모델 |
| `convergence_threshold` | `float` | `0.01` | 수렴 판단 임계값 |
| `max_iter` | `int` | `20` | 레이어당 최대 반복 횟수 |
| `recursive` | `bool` | `True` | 재귀 추론 활성화 |
| `max_recursion` | `int` | `10` | 최대 재귀 깊이 |
| `device` | `str \| None` | `None` | 대상 디바이스 (`None`이면 자동 감지) |
| `precision` | `Precision \| None` | `None` | 모델 정밀도: `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"int4"` |

**반환:** 패치된 동일 모델 (in-place).

**사용 예:**

```python
from salad_kit import SALADInjector
model = SALADInjector.inject(model, precision="fp16")
```

### `SALADInjector.train_gates(model, dataset, **kwargs) -> dict`

기본 모델 가중치는 동결하고 ConvergenceGate 파라미터만 학습합니다.

| 파라미터 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `model` | `nn.Module` | *(필수)* | 주입된 모델 |
| `dataset` | `Dataset` | *(필수)* | `input_ids` 포함 HuggingFace 데이터셋 |
| `epochs` | `int` | `1` | 학습 에폭 |
| `lr` | `float` | `1e-4` | 학습률 |
| `convergence_reward` | `bool` | `True` | 수렴 기반 보상 사용 |
| `batch_size` | `int` | `2` | 배치 크기 |

**반환:** `{"final_loss": float, "steps": int}`

---

## `salad_kit.ConvergenceGate`

미분 가능한 수렴 게이트 모듈.

### 생성자

```python
ConvergenceGate(config: ConvergenceGateConfig | None = None)
```

### `ConvergenceGateConfig`

| 필드 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `threshold` | `float` | `0.01` | 수렴 임계값 |
| `max_iter` | `int` | `20` | 최대 반복 |
| `eps` | `float` | `1e-8` | 수치 안정성 엡실론 |
| `trainable_threshold` | `bool` | `True` | 임계값 학습 허용 |
| `trainable_scale` | `bool` | `True` | 스케일 학습 허용 |

### `forward(current, previous) -> GateDecision`

| 필드 | 타입 | 설명 |
|---|---|---|
| `converged` | `bool` | 수렴 도달 여부 |
| `delta` | `Tensor` | 원시 상대 델타 |
| `scaled_delta` | `Tensor` | scale × delta (미분 가능) |

---

## `salad_kit.RecursiveWrapper`

`model.generate()`를 재귀적 자기 개선으로 래핑합니다.

### `RecursiveConfig`

| 필드 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `enabled` | `bool` | `True` | 재귀 추론 활성화 |
| `max_recursion` | `int` | `10` | 최대 재귀 깊이 |
| `min_improvement` | `int` | `1` | 최소 토큰 수 개선 |
| `patience` | `int` | `2` | 중단 전 인내 횟수 |

---

## `salad_kit.ModelDetector`

5개 모델 패밀리의 디코더 레이어 구조를 자동 감지합니다.

### `ModelDetector.detect(model) -> ModelSpec`

지원 패밀리: **Qwen**, **Llama**, **Gemma**, **Mistral**, **Phi**.

### `ModelSpec`

| 필드 | 타입 | 설명 |
|---|---|---|
| `family` | `str` | 감지된 모델 패밀리 |
| `layer_container_path` | `str` | 레이어 컨테이너 경로 (점 구분) |
| `n_layers` | `int` | 디코더 레이어 수 |

---

## `salad_kit.SelfPlayTrainer`

수렴 기반 자기 대전(Self-Play) 학습기.

### 생성자

```python
SelfPlayTrainer(model, tokenizer, config: SelfPlayConfig | None = None)
```

### `SelfPlayConfig`

| 필드 | 타입 | 기본값 | 설명 |
|---|---|---|---|
| `temperatures` | `list[float]` | `[0.5, 0.7, 0.9, 1.1, 1.3]` | 샘플링 온도 |
| `n_candidates` | `int` | `5` | 질문당 후보 수 |
| `iter_gap_threshold_ratio` | `float` | `0.10` | 학습할 최소 갭 비율 |
| `worst_weight` | `float` | `0.3` | 최악 후보 페널티 가중치 |
| `lr` | `float` | `1e-5` | 학습률 |
| `rounds` | `int` | `10` | 자기 대전 라운드 |
| `questions_per_round` | `int` | `20` | 라운드당 샘플 질문 수 |
| `max_new_tokens` | `int` | `64` | 생성 시 최대 새 토큰 수 |

### 핵심 메서드

- `generate_with_convergence(prompt, temperature) -> (str, float)`
- `self_play_round(questions) -> list[dict]`
- `train_step(results) -> Tensor`

### `run_self_play(model, tokenizer, questions, config) -> dict`

전체 루프 실행. 반환: `{"history": [...], "best_avg_iter": float, "rounds": int}`.

---

## `salad_kit.quantization`

### `is_quantized(model) -> bool`

GPTQ, AWQ, bitsandbytes 양자화를 감지합니다.

### `detect_quantization_type(model) -> str`

반환: `"gptq"`, `"awq"`, `"bnb_int4"`, `"bnb_int8"`, 또는 `"none"`.

---

## `salad_kit.visualization`

### `collect_convergence_stats(model) -> dict`

순전파 후 레이어별 반복 횟수와 델타 값을 수집합니다.

### `plot_layer_iterations(stats, save_path=None) -> Figure`

레이어별 수렴 반복 횟수 바 차트.

### `plot_delta_curve(stats, save_path=None) -> Figure`

레이어별 델타 값 라인 차트.

### `plot_convergence_heatmap(stats_list, save_path=None) -> Figure`

복수 순전파에 걸친 히트맵.

---

## 유틸리티

### `salad_kit.utils.pick_device(preferred=None) -> str`

최적 디바이스 자동 감지 (`cuda` > `mps` > `cpu`).

### `salad_kit.utils.resolve_torch_dtype(precision) -> torch.dtype | None`

정밀도 문자열을 `torch.dtype`으로 변환.
