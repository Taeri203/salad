# SALAD: A Training-Free Model Quality Metric via Convergence Score Separation

---

## Abstract

Evaluating large language model (LLM) quality typically requires expensive benchmark suites, thousands of labeled examples, and full inference over long outputs. We propose a radically cheaper alternative: the **SALAD convergence score**, a scalar derived from a single forward pass through 100 carefully designed queries. By measuring how a model's hidden-state dynamics separate between factual-retrieval and creative-reasoning queries—quantified as Cohen's *d*—we obtain a training-free, inference-free proxy for model quality. Across 11 models spanning 0.5B to 32B parameters and eight model families, the SALAD separation metric correlates strongly with MMLU scores (Pearson *r* = 0.79, *p* = 0.004, R² = 0.62). The entire evaluation pipeline requires fewer than 100 forward passes, no generation, no labeled answers, and no additional training. We accompany this work with SALAD Kit, a reference implementation that computes this metric for any HuggingFace model in three lines of code.

---

## 1  Introduction

Evaluating the quality of large language models is paradoxically expensive. Standard benchmarks such as MMLU (Hendrycks et al., 2021), HellaSwag (Zellers et al., 2019), and ARC (Clark et al., 2018) require thousands of inference passes with full token generation, careful prompt formatting, and answer extraction heuristics. The cost scales linearly with model size and benchmark length, creating a practical barrier: a single MMLU evaluation on a 70B model can take hours on high-end hardware. Worse, benchmark contamination—where training data overlaps with evaluation sets—increasingly undermines the validity of these scores (Zhou et al., 2023).

These issues motivate a fundamental question: *can we estimate model quality from internal representations alone, without generating any answers?*

We answer affirmatively. Our key insight is that **well-trained models exhibit sharper internal separation between different types of cognitive demands**. When a capable model processes a factual question ("What year was the Korean alphabet created?"), its hidden states shift differently across layers compared to a creative question ("Is free will real?"). A weak model shows muddled, overlapping dynamics for both query types. We formalize this observation as the **SALAD convergence score separation**: the Cohen's *d* between factual and creative convergence score distributions.

This idea draws on a simple intuition: a model that has learned to reliably store and retrieve knowledge should exhibit distinct internal processing patterns for knowledge retrieval versus open-ended reasoning. The degree of this distinction—the separation—reflects how well-organized the model's internal representations are, which in turn reflects overall model quality.

**Contributions:**

1. We introduce **convergence score separation** (Cohen's *d*) as a training-free, inference-free proxy for LLM quality that requires only 100 forward passes and no answer generation.
2. We demonstrate a **statistically significant correlation** with MMLU (Pearson *r* = 0.79, *p* = 0.004, R² = 0.62) across 11 models from 8 families spanning 0.5B–32B parameters.
3. We provide **negative results on layer pruning and early exit** based on convergence scores, establishing the boundaries of what the signal can and cannot predict.

*Takeaway: The degree to which a model internally distinguishes query types predicts its benchmark performance, and this distinction can be measured in seconds.*

---

## 2  Related Work

### 2.1  Hidden-State Geometry

A growing body of work investigates the geometric properties of transformer hidden states. Ethayarajh (2019) showed that contextual word representations become increasingly anisotropic in deeper layers. Cai et al. (2021) demonstrated that representation quality, measured via isotropy and inter-cluster distance, correlates with downstream task performance. Our convergence score captures a complementary geometric property: the *magnitude of layer-wise perturbation*, which we show separates query types and predicts model quality.

### 2.2  Probing and Internal Signal Methods

Probing classifiers (Belinkov, 2022) extract task-relevant information from hidden states but require labeled data and training. Recent training-free alternatives include D²HScore (Mundler et al., 2025), which tracks attention key drift for hallucination detection; RAUQ (Duan et al., 2025), which detects attention weight drops; and EigenScore (Chen et al., 2024), which estimates confidence via embedding covariance eigenvalues. All three target token-level or sequence-level hallucination/confidence and require either attention matrix access or multiple sampling passes. SALAD differs fundamentally: it operates in the residual stream, requires a single forward pass per query, and targets *model-level quality estimation* rather than instance-level reliability.

**Table 1.** Comparison with internal-signal methods.

| Method | Signal Source | Granularity | Passes | Training | Target |
|---|---|---|---|---|---|
| D²HScore | Attention key drift | Token | 1 | None | Hallucination detection |
| RAUQ | Attention weight drop | Token | 1 | None | Hallucination detection |
| EigenScore | Embedding covariance | Sequence | ≥5 | None | Confidence estimation |
| Probing | Hidden states | Layer | 1 | Required | Task classification |
| **SALAD** | **Hidden-state delta** | **Model** | **1** | **None** | **Model quality estimation** |

### 2.3  Efficient Model Evaluation

Efficient evaluation methods attempt to reduce the cost of benchmarking. Item response theory (IRT) approaches (Polo et al., 2024) select informative subsets of benchmark items. Anchor models (Vivek et al., 2024) extrapolate performance from a small evaluation set. These methods still require answer generation and ground-truth labels. SALAD requires neither—it derives its signal entirely from internal dynamics, making it orthogonal and potentially complementary to these approaches.

*Takeaway: Unlike prior internal-signal methods that target instance-level reliability, SALAD is the first to use hidden-state dynamics as a model-level quality metric.*

---

## 3  Method

### 3.1  Convergence Score

Given a transformer with $L$ decoder layers, let $f_l$ denote the $l$-th layer. For an input hidden state $\mathbf{h}^{(l-1)} \in \mathbb{R}^{n \times d}$ (sequence length $n$, hidden dimension $d$), the layer output is $\mathbf{h}^{(l)} = f_l(\mathbf{h}^{(l-1)})$. The **per-layer convergence delta** is:

$$\delta_l = \frac{\lVert \mathbf{h}^{(l)} - \mathbf{h}^{(l-1)} \rVert_2}{\lVert \mathbf{h}^{(l)} \rVert_2 + \epsilon}$$

where $\lVert \cdot \rVert_2$ denotes the $L_2$ norm computed per-token along the hidden dimension and averaged across the sequence, and $\epsilon = 10^{-8}$ prevents division by zero. This is a normalized distance metric: $\delta_l = 0$ when the layer acts as identity, and $\delta_l$ grows as the layer applies larger transformations. The **model-level convergence score** for a single query is:

$$C = \frac{1}{L} \sum_{l=1}^{L} \delta_l$$

This score measures the average magnitude of hidden-state transformation across all layers. A higher $C$ indicates that the model's representations are shifting more aggressively—the model is "working harder" to process the query.

### 3.2  Cohen's *d* as a Separation Metric

Given a set of factual queries $\mathcal{F}$ and creative queries $\mathcal{C}$, we compute convergence scores $\{C_i^F\}_{i=1}^{|\mathcal{F}|}$ and $\{C_j^C\}_{j=1}^{|\mathcal{C}|}$. The **SALAD separation metric** is Cohen's *d*:

$$d = \frac{\bar{C}^F - \bar{C}^C}{s_p}$$

where $\bar{C}^F$ and $\bar{C}^C$ are group means, and $s_p$ is the pooled standard deviation:

$$s_p = \sqrt{\frac{(|\mathcal{F}|-1) \cdot s_F^2 + (|\mathcal{C}|-1) \cdot s_C^2}{|\mathcal{F}| + |\mathcal{C}| - 2}}$$

A larger $d$ indicates cleaner separation between the two query types. Our central claim is that $d$ positively correlates with model quality as measured by established benchmarks.

### 3.3  Query Design Principles

The quality of the separation metric depends on the query sets being well-designed:

- **Factual queries** ($|\mathcal{F}| = 50$): Drawn from TriviaQA validation (Joshi et al., 2017). These require retrieval of specific stored knowledge with low answer entropy.
- **Creative queries** ($|\mathcal{C}| = 50$): Curated open-ended questions spanning 10 categories (metaphysics, ethics, epistemology, aesthetics, social philosophy, speculative scenarios, personal identity, philosophy of mind, future & technology, meaning & purpose). These have high answer entropy with no single correct response.
- **Language control**: All queries are in English to avoid confounding cross-lingual processing effects.
- **Balance**: Equal group sizes ensure Cohen's *d* is unbiased.

### 3.4  Evaluation Pipeline

The complete SALAD benchmark pipeline:

1. **Inject** convergence monitoring into the model (3 lines of code, no parameter modification).
2. **Forward pass** each of the 100 queries with `max_new_tokens=1` (no generation).
3. **Collect** per-query convergence scores; partition into factual and creative groups.
4. **Compute** Cohen's *d*, optimal routing accuracy (threshold sweep), and report.

Total cost: ~100 forward passes of a single input token. For a 4B model on a single GPU, this completes in under 10 seconds.

*Takeaway: The SALAD metric requires only 100 forward passes, no generation, no labels, and no training—making it orders of magnitude cheaper than standard benchmarks.*

---

## 4  Experiments

### 4.1  Setup

| Component | Detail |
|---|---|
| **Models** | 11 models across 8 families |
| **Families** | TinyLlama, SmolLM, StableLM, Qwen2.5, Qwen3, Falcon, Mistral, OLMo, Yi |
| **Parameters** | 0.5B – 32B |
| **Injection** | `max_iter=1` (monitoring only), `precision=fp16` |
| **Probe** | `max_new_tokens=1`, `do_sample=False` (single forward pass, no generation) |
| **Quantization** | 4-bit NF4 (bitsandbytes) for 7B+ models |
| **Queries** | 50 factual (TriviaQA) + 50 creative (curated) |
| **Benchmarks** | MMLU + HellaSwag (published scores from model cards) |
| **Hardware** | Single NVIDIA RTX 4090 (24GB), Windows, PyTorch 2.x, Transformers 4.57 |

### 4.2  Main Results

**Table 2.** SALAD convergence score separation across 11 models from 8 families.

| Model | Family | Params | MMLU (%) | HellaSwag (%) | Cohen's *d* | Routing Acc |
|---|---|---|---|---|---|---|
| TinyLlama-1.1B | TinyLlama | 1.1B | 25 | 60 | 0.921 | 70% |
| SmolLM2-1.7B | SmolLM | 1.7B | 29 | 46 | 0.487 | 64% |
| StableLM-2-1.6B | StableLM | 1.6B | 41 | 70 | 1.612 | 86% |
| Qwen2.5-0.5B | Qwen2.5 | 0.5B | 47 | 49 | 1.506 | 82% |
| Falcon3-7B | Falcon | 7B | 60 | 78 | 1.357 | 79% |
| Mistral-7B | Mistral | 7B | 62 | 81 | 0.885 | 72% |
| OLMo-2-7B | OLMo | 7B | 63 | 80 | 1.301 | 76% |
| Yi-1.5-6B | Yi | 6B | 63 | 76 | 1.121 | 75% |
| Qwen2.5-7B | Qwen2.5 | 7B | 74 | 78 | 2.724 | 94% |
| Qwen3-4B | Qwen3 | 4B | 82 | 79 | 3.153 | 94% |
| Qwen3-32B | Qwen3 | 32B | 85 | 85 | 3.084 | 93% |

All 11 models exhibit the same directional pattern: **factual > creative**. Cohen's *d* ranges from 0.49 (SmolLM2-1.7B) to 3.15 (Qwen3-4B), spanning nearly an order of magnitude across model families and scales.

### 4.3  Correlation Analysis

**Table 3.** Pearson correlation between benchmark scores and SALAD Cohen's *d* (N=11).

| Benchmark | Pearson *r* | p-value | R² | Significant (α=0.05) |
|---|---|---|---|---|
| **MMLU** | **0.7864** | **0.0041** | **0.6184** | **Yes** |
| HellaSwag | 0.5232 | 0.0986 | 0.2738 | No |

Cohen's *d* explains 62% of MMLU variance (r=0.79, p=0.004) across 11 models from 8 families. The reduction from r=0.91 in the Qwen-only sample to r=0.79 in the diverse sample reflects the removal of within-family scaling bias, yielding a more conservative and credible estimate. HellaSwag shows a weaker, non-significant correlation (r=0.52, p=0.10), suggesting that SALAD primarily captures knowledge-retrieval differentiation rather than commonsense reasoning ability.

### 4.4  Ceiling Effect

Qwen3-4B (MMLU 82%, *d* = 3.153) and Qwen3-32B (MMLU 85%, *d* = 3.084) show nearly identical *d* values despite a 3-point MMLU gap and an 8× parameter difference. This suggests a **ceiling effect**: once a model achieves near-complete score separation (*d* > 3, corresponding to <6% overlap between distributions), further improvements in model quality no longer increase *d*. The metric is most discriminative in the 29–74% MMLU range.

This ceiling is expected. Cohen's *d* measures distributional overlap; once overlap approaches zero, further quality improvements manifest in other ways (better calibration, broader knowledge) that the convergence score does not capture. The ceiling is observed exclusively in the Qwen3 family, suggesting it may reflect a family-specific training characteristic rather than a universal property of high-capability models.

### 4.5  Routing Accuracy and MMLU

Routing accuracy (the optimal threshold's classification accuracy between factual and creative queries) also correlates with MMLU (*r* = 0.88) but is a coarser metric. The non-linear saturation of routing accuracy at ~94% for models above MMLU 74% makes it less useful as a continuous quality predictor. Cohen's *d* provides finer granularity.

**Figure 1.** SALAD Cohen's *d* versus MMLU score across 11 models from 8 families.
The dashed line shows the least-squares linear fit.
Pearson *r* = 0.79, *p* = 0.004, R² = 0.62.
*(Figure: `results/benchmark/mmlu_vs_cohens_d.png`)*

*Takeaway: Across 11 models from 8 families, SALAD Cohen's d explains 62% of MMLU variance (r = 0.79, p = 0.004)—a statistically significant result robust to family diversity.*

---

## 5  Analysis

### 5.1  Why Does Separation Occur?

To understand the source of the signal, we analyzed per-layer convergence scores for Qwen3-4B using 20 factual and 20 creative queries (Section 3.1 probe applied per-layer).

**Key finding: The separation is not uniform across layers.**

| Layer Region | Layers | Avg Gap (F−C) | Interpretation |
|---|---|---|---|
| Input embedding | L0 | +0.001 | No separation (trivial) |
| Early semantic | L6 | **+0.054** | Strongest separation; initial meaning encoding |
| Mid-range | L7–L19 | +0.003 | Weak, sometimes reversed |
| Deep reasoning | L29–L33 | **+0.035** | Strong separation; abstract reasoning stage |
| Output projection | L35 | +0.025 | Moderate; final assembly |

Layer 6 alone accounts for the largest single-layer gap (+0.054), suggesting that the initial semantic encoding stage is where the model first distinguishes query types. The deep layers (L29–L33) show a second peak, indicating that abstract reasoning also contributes to the separation. Mid-range layers (L7–L19) show minimal or even reversed gaps, suggesting they perform query-type-agnostic processing.

This two-peak pattern aligns with the "encoding → processing → decoding" hypothesis of transformer computation (Geva et al., 2022): early layers encode input meaning, middle layers perform general computation, and late layers prepare output-specific representations.

### 5.2  What SALAD Cannot Do: Layer Pruning and Early Exit

To establish the boundaries of the convergence signal, we conducted two additional experiments:

**Layer pruning experiment.** We replaced the 12 layers with the lowest convergence scores (L15–L21, L24–L28; 33% of the network) with identity functions. Result: accuracy dropped from 30% to **0%** on TriviaQA (10 questions), with 31.6% speed improvement. The model produced incoherent text. This demonstrates that **low convergence score ≠ unimportant layer**. A low score indicates stable, already-converged processing—not redundancy.

**Early exit experiment.** We implemented convergence-based early exit: if 5 consecutive layers show delta < 0.30, terminate processing. Result: early exit triggered in 35% of questions, but **0/7 early-exit answers were correct** (versus 40% accuracy for full model). All 4 previously correct answers degraded to incorrect.

These negative results are informative. They establish that the convergence score is a **model-level distributional signal**, not a layer-level importance signal. The score predicts *how a model will behave across a population of queries*, not *which layers can be safely removed for a given query*. This distinction is crucial for practitioners considering SALAD for efficiency optimization.

*Takeaway: Convergence scores predict model quality but do not indicate layer redundancy. Low-scoring layers are stably converged, not expendable.*

### 5.3  Family-Level Analysis: Training Paradigm vs. Raw Capability

A notable outlier in the correlation is Mistral-7B (MMLU 62%, d=0.885), which underperforms relative to its benchmark score compared to Qwen2.5-7B (MMLU 74%, d=2.724). This divergence suggests that SALAD does not purely measure raw capability: it may also capture **how a model is trained to differentiate query types internally**.

Models in the Qwen family consistently exhibit higher Cohen's d at comparable MMLU scores. One plausible explanation is that Qwen's training pipeline—including its instruction tuning and RLHF stage—emphasizes cleaner internal separation between knowledge retrieval and open-ended generation tasks. Mistral's lower d despite competitive MMLU may reflect a training approach that achieves similar external performance through different internal computational strategies.

This observation introduces a nuanced interpretation: **SALAD measures a specific dimension of model quality—internal query-type differentiation—which correlates with but is not identical to general benchmark performance.** Future work examining training recipes (SFT data composition, RLHF reward signals) alongside SALAD scores may yield deeper insight into what drives internal representation separation.

### 5.4  Limitations

1. **Family representation at high capability levels.** While we expanded evaluation to 11 models across 8 families, the Qwen family (3 models) remains over-represented at the high-performance end (MMLU >74%). The ceiling effect observed at d≈3.1 is exclusively Qwen3, and cross-family validation at high capability levels (MMLU >75%) with non-Qwen models remains an open question.
2. **Benchmark specificity.** SALAD correlates significantly with MMLU (r=0.79) but not with HellaSwag (r=0.52, p=0.10), suggesting the metric captures knowledge-retrieval differentiation specifically. Correlating with additional benchmarks (ARC, GPQA, HumanEval) would clarify which dimensions of model quality SALAD reflects.
3. **Query set sensitivity.** We use 100 fixed queries. The metric's sensitivity to query set composition, category balance, and query count is unexplored. A minimal viable query set (e.g., 20 queries) may suffice, but this requires ablation.
4. **Ceiling effect.** For models above MMLU ~80%, *d* saturates near 3.0 and loses discriminative power. The metric is most useful for comparing models in the 30–80% MMLU range.

---

## 6  Conclusion

We have introduced the **SALAD convergence score separation** as a training-free, inference-free metric for estimating LLM quality. The key finding is that well-trained models exhibit sharper internal separation between factual and creative query processing, quantifiable as Cohen's *d*, which significantly correlates with MMLU scores (*r* = 0.79, *p* = 0.004, R² = 0.62) across 11 models and 8 families.

The metric's appeal lies in its simplicity: 100 forward passes, no answer generation, no labeled data, no additional training. The entire evaluation completes in under 10 seconds for a 4B model on a single GPU.

We also provide informative negative results. The convergence score does not predict individual layer importance: pruning low-scoring layers destroys output quality, and convergence-based early exit fails entirely. This clarifies that the signal is a **population-level distributional property** of models, not a per-instance computational shortcut.

**Future directions:**

- Expanding to even more model families and larger N for stronger statistical power, particularly at high capability levels (MMLU >75%) where Qwen currently dominates.
- Investigating why HellaSwag shows weaker correlation than MMLU, and correlating with additional benchmarks (ARC, GPQA, HumanEval) to map which aspects of model quality SALAD captures.
- Investigating multi-class query separation (factual, mathematical, code, creative) for richer quality profiles.
- Combining SALAD with IRT-based efficient evaluation for ultra-low-cost model ranking.

---

## Appendix A: Reproducibility

All experiments can be reproduced with:

```bash
# Full benchmark (11 models, correlation analysis, scatter plots)
python scripts/salad_benchmark.py

# Replot from cached results
python scripts/salad_benchmark.py --only-plot

# Individual model routing test (200 questions)
python scripts/routing_test_200.py --model Qwen/Qwen3-4B

# Layer-level analysis
python scripts/layer_analysis.py

# Layer pruning experiment
python scripts/layer_skip_experiment.py

# Early exit experiment
python scripts/early_exit_experiment.py
```

Hardware: Single NVIDIA RTX 4090 (24GB VRAM). Software: Python 3.12, PyTorch 2.x, Transformers 4.57, bitsandbytes (for 4-bit quantization).

## Appendix B: SALAD Kit Integration

```python
from transformers import AutoModelForCausalLM
from salad_kit import SALADInjector

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype="float16")
model = SALADInjector.inject(model, max_iter=1, precision="fp16", device="cuda")

# After any forward pass:
score = model._salad_last_convergence_score  # float, higher = more factual
```

The injector auto-detects decoder layer containers for LLaMA, Qwen, Gemma, Mistral, Phi, SmolLM, GPT-2, and GPT-NeoX architectures.

## Appendix C: Query Sets

- **Factual**: First 50 questions from TriviaQA validation split (`trivia_qa/unfiltered`).
- **Creative**: 50 English open-ended questions from `data/creative_100.json`, sampled evenly across 10 categories (5 each): metaphysics, ethics, epistemology, aesthetics, social philosophy, speculative scenarios, personal identity, philosophy of mind, future & technology, and meaning & purpose.

## Appendix D: Full Per-Model Results

| Model | Family | MMLU | HellaSwag | Cohen's *d* | Routing Acc |
|---|---|---|---|---|---|
| TinyLlama-1.1B | TinyLlama | 25% | 60% | 0.921 | 70% |
| SmolLM2-1.7B | SmolLM | 29% | 46% | 0.487 | 64% |
| StableLM-2-1.6B | StableLM | 41% | 70% | 1.612 | 86% |
| Qwen2.5-0.5B | Qwen2.5 | 47% | 49% | 1.506 | 82% |
| Falcon3-7B | Falcon | 60% | 78% | 1.357 | 79% |
| Mistral-7B | Mistral | 62% | 81% | 0.885 | 72% |
| OLMo-2-7B | OLMo | 63% | 80% | 1.301 | 76% |
| Yi-1.5-6B | Yi | 63% | 76% | 1.121 | 75% |
| Qwen2.5-7B | Qwen2.5 | 74% | 78% | 2.724 | 94% |
| Qwen3-4B | Qwen3 | 82% | 79% | 3.153 | 94% |
| Qwen3-32B | Qwen3 | 85% | 85% | 3.084 | 93% |

## Appendix E: Layer-Level Convergence Analysis (Qwen3-4B)

Per-layer gap between factual and creative convergence scores (20 queries each):

| Layer | Factual | Creative | Gap | Note |
|---|---|---|---|---|
| L0 | 0.997 | 0.996 | +0.001 | Input embedding (trivially high) |
| L6 | **0.641** | **0.587** | **+0.054** | **Peak separation** |
| L9 | 0.443 | 0.427 | +0.016 | Moderate |
| L17 | 0.282 | 0.282 | 0.000 | Zero gap (query-agnostic) |
| L29 | 0.293 | 0.261 | **+0.032** | Deep reasoning peak |
| L31 | 0.276 | 0.241 | **+0.035** | Deep reasoning peak |
| L33 | 0.303 | 0.263 | **+0.039** | Deep reasoning peak |
| L35 | 0.888 | 0.863 | +0.025 | Output projection |

Two-peak pattern: early semantic encoding (L6) and deep reasoning (L29–L33).
