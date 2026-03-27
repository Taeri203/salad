# SALAD Kit — API Reference

> **Version 0.1.0** | Superposition Adaptive Learning Architecture for Devices

---

## `salad_kit.SALADInjector`

The primary entry point. Injects convergence gates and optional recursive inference into any HuggingFace `CausalLM`.

### `SALADInjector.inject(model, **kwargs) -> nn.Module`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `nn.Module` | *(required)* | A HuggingFace CausalLM model |
| `convergence_threshold` | `float` | `0.01` | Delta threshold for convergence |
| `max_iter` | `int` | `20` | Maximum re-execution iterations per layer |
| `recursive` | `bool` | `True` | Enable recursive inference on `generate()` |
| `max_recursion` | `int` | `10` | Maximum recursion depth |
| `device` | `str \| None` | `None` | Target device (auto-detected if `None`) |
| `precision` | `Precision \| None` | `None` | Model precision: `"fp32"`, `"fp16"`, `"bf16"`, `"int8"`, `"int4"` |

**Returns:** The same model, patched in-place.

**Example:**

```python
from salad_kit import SALADInjector
model = SALADInjector.inject(model, precision="fp16")
```

### `SALADInjector.train_gates(model, dataset, **kwargs) -> dict`

Train only the ConvergenceGate parameters while keeping base model weights frozen.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `nn.Module` | *(required)* | An injected model |
| `dataset` | `Dataset` | *(required)* | HuggingFace-style dataset with `input_ids` |
| `epochs` | `int` | `1` | Training epochs |
| `lr` | `float` | `1e-4` | Learning rate |
| `convergence_reward` | `bool` | `True` | Use convergence-based reward |
| `batch_size` | `int` | `2` | Batch size |

**Returns:** `{"final_loss": float, "steps": int}`

---

## `salad_kit.ConvergenceGate`

Differentiable convergence gate module.

### Constructor

```python
ConvergenceGate(config: ConvergenceGateConfig | None = None)
```

### `ConvergenceGateConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `threshold` | `float` | `0.01` | Convergence threshold |
| `max_iter` | `int` | `20` | Max iterations |
| `eps` | `float` | `1e-8` | Numerical stability epsilon |
| `trainable_threshold` | `bool` | `True` | Allow threshold to be trained |
| `trainable_scale` | `bool` | `True` | Allow scale to be trained |

### `forward(current, previous) -> GateDecision`

| Field | Type | Description |
|---|---|---|
| `converged` | `bool` | Whether convergence was reached |
| `delta` | `Tensor` | Raw relative delta |
| `scaled_delta` | `Tensor` | Scale × delta (differentiable) |

---

## `salad_kit.RecursiveWrapper`

Wraps `model.generate()` for recursive self-refinement.

### `RecursiveConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `enabled` | `bool` | `True` | Enable recursive inference |
| `max_recursion` | `int` | `10` | Maximum recursion depth |
| `min_improvement` | `int` | `1` | Minimum token count improvement |
| `patience` | `int` | `2` | Patience before stopping |

---

## `salad_kit.ModelDetector`

Auto-detects decoder layer structure for 5 model families.

### `ModelDetector.detect(model) -> ModelSpec`

Supported families: **Qwen**, **Llama**, **Gemma**, **Mistral**, **Phi**.

### `ModelSpec`

| Field | Type | Description |
|---|---|---|
| `family` | `str` | Detected model family |
| `layer_container_path` | `str` | Dot-separated path to the layer container |
| `n_layers` | `int` | Number of decoder layers |

---

## `salad_kit.SelfPlayTrainer`

Convergence-guided self-play trainer.

### Constructor

```python
SelfPlayTrainer(model, tokenizer, config: SelfPlayConfig | None = None)
```

### `SelfPlayConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `temperatures` | `list[float]` | `[0.5, 0.7, 0.9, 1.1, 1.3]` | Sampling temperatures |
| `n_candidates` | `int` | `5` | Candidates per question |
| `iter_gap_threshold_ratio` | `float` | `0.10` | Min gap ratio to train |
| `worst_weight` | `float` | `0.3` | Penalty weight for worst candidate |
| `lr` | `float` | `1e-5` | Learning rate |
| `rounds` | `int` | `10` | Self-play rounds |
| `questions_per_round` | `int` | `20` | Questions sampled per round |
| `max_new_tokens` | `int` | `64` | Max new tokens per generation |

### Key Methods

- `generate_with_convergence(prompt, temperature) -> (str, float)`
- `self_play_round(questions) -> list[dict]`
- `train_step(results) -> Tensor`

### `run_self_play(model, tokenizer, questions, config) -> dict`

High-level loop returning `{"history": [...], "best_avg_iter": float, "rounds": int}`.

---

## `salad_kit.quantization`

### `is_quantized(model) -> bool`

Detect GPTQ, AWQ, or bitsandbytes quantization.

### `detect_quantization_type(model) -> str`

Returns: `"gptq"`, `"awq"`, `"bnb_int4"`, `"bnb_int8"`, or `"none"`.

---

## `salad_kit.visualization`

### `collect_convergence_stats(model) -> dict`

Collects per-layer iteration counts and delta values after a forward pass.

### `plot_layer_iterations(stats, save_path=None) -> Figure`

Bar chart of convergence iterations per layer.

### `plot_delta_curve(stats, save_path=None) -> Figure`

Line chart of delta values per layer.

### `plot_convergence_heatmap(stats_list, save_path=None) -> Figure`

Heatmap across multiple forward passes.

---

## Utilities

### `salad_kit.utils.pick_device(preferred=None) -> str`

Auto-detect best available device (`cuda` > `mps` > `cpu`).

### `salad_kit.utils.resolve_torch_dtype(precision) -> torch.dtype | None`

Map precision string to `torch.dtype`.
