# Self-Play Training Guide

## Overview

Convergence-guided self-play uses the **convergence iteration count** as a quality signal. The key insight: outputs that cause the model's convergence gates to iterate more times indicate deeper processing and higher confidence answers.

## How It Works

```
┌─────────────────────────────────────────────────┐
│ 1. Generate N candidates at different temps      │
│ 2. Rank by convergence iterations (higher=better)│
│ 3. Contrastive loss: best_loss - w * worst_loss  │
│ 4. Update model to favor high-convergence outputs│
└─────────────────────────────────────────────────┘
```

### Step-by-step

1. **Candidate Generation**: For each question, generate `n_candidates` responses at different temperatures (e.g., 0.5, 0.7, 0.9, 1.1, 1.3).

2. **Convergence Ranking**: After each generation, `model._salad_last_mean_iter` contains the average convergence iterations across all layers. Higher values = more refinement = better quality signal.

3. **Best/Worst Selection**: Sort candidates by iteration count. The highest-iteration candidate is "best", the lowest is "worst".

4. **Contrastive Training**: The loss function encourages the model to produce outputs similar to the "best" candidate while discouraging "worst" outputs:
   ```
   loss = cross_entropy(best) - worst_weight × cross_entropy(worst)
   ```

5. **Iteration Gap Filter**: Only pairs with a sufficient iteration gap (default: 10% of best's count) are used for training, avoiding noise from weak signals.

## Usage

### Basic Self-Play

```python
from salad_kit import SALADInjector, SelfPlayTrainer, SelfPlayConfig

model = SALADInjector.inject(model)

config = SelfPlayConfig(
    temperatures=[0.5, 0.7, 0.9, 1.1, 1.3],
    n_candidates=5,
    worst_weight=0.3,
    rounds=10,
    questions_per_round=20,
    lr=1e-5,
)

trainer = SelfPlayTrainer(model, tokenizer, config)
```

### One-Shot Loop

```python
from salad_kit import run_self_play

questions = [
    "What is quantum computing?",
    "Explain backpropagation.",
    "How does attention work in transformers?",
    # ... more questions
]

summary = run_self_play(model, tokenizer, questions, config=config)
print(f"Best avg iterations: {summary['best_avg_iter']:.1f}")
print(f"Final loss: {summary['history'][-1]['loss']:.4f}")
```

### Manual Round Control

```python
for round_n in range(10):
    results = trainer.self_play_round(questions[:20])
    loss = trainer.train_step(results)

    if loss.requires_grad:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    avg_iter = sum(r["best"].iter_count for r in results) / len(results)
    print(f"Round {round_n+1}: avg_iter={avg_iter:.1f}, loss={loss.item():.4f}")
```

## Configuration Tips

| Parameter | Recommended | Notes |
|---|---|---|
| `temperatures` | `[0.5, 0.7, 0.9, 1.1, 1.3]` | Wider range = more diversity |
| `n_candidates` | 3-5 | More = better ranking but slower |
| `worst_weight` | 0.2-0.4 | Too high penalizes exploration |
| `lr` | 1e-5 to 5e-5 | Lower for stability |
| `rounds` | 5-20 | Monitor convergence |

## Monitoring

After each round, check:
- **avg_iter**: Should trend upward initially then stabilize
- **loss**: Should decrease over rounds
- **convergence gap**: Difference between best and worst should narrow

## Integration with Gate Training

Self-play and gate training are complementary:

1. First, inject SALAD and train gates for basic convergence behavior
2. Then, run self-play to refine the model's ability to generate high-convergence outputs
3. Optionally, alternate between gate training and self-play rounds
