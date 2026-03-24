# Phase 4: Customizable Training Loop

## Objective

Train a policy model with pluggable architecture.

## Baseline Model (CNN)

Input features:

- Maze tensor: `[B, N, N]`
- Position encoding: `x`, `y` (normalized and fused before final head)

Model flow:

- Conv encoder over maze map
- Global pooling
- Concatenate pooled map feature with normalized position
- MLP head outputs 4 action logits

## Model Contract

```python
class PolicyModel(nn.Module):
    def forward(self, maze_tensor, pos_tensor):
        """Return logits with shape [B, 4]."""
```

## Train Loop Steps

1. Build DataLoader for train/val.
2. Instantiate model (default CNN, support custom model factory).
3. Loss: `CrossEntropyLoss`.
4. Optimizer: `Adam`.
5. Epoch loop:

- forward
- loss backward
- optimizer step
- log train loss/acc
- run val evaluation

6. Save best checkpoint by val accuracy.

## API Draft

```python
def train_policy(
    train_ds,
    val_ds,
    model_factory=None,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cpu",
):
    ...
```

## Script Entry

Create scripts:

- `scripts/train_policy.py`
- `scripts/validate_policy.py`
- Parse args: `--n --num-mazes --epochs --batch-size --lr --seed --device`
- Train script prints final metrics and checkpoint path
- Validate script loads checkpoint and reports loss/acc on val/test split

Validation script core args:

- `--checkpoint`
- `--split {val,test}`
- `--n --num-mazes --wall-prob --batch-size --seed --device`

## Smoke Validation Target

- 1-2 epochs on small data should run without errors
- Accuracy should beat random baseline (random = 25%) on easy config

## Optional Extensions

- Weighted CE loss for class imbalance
- Early stopping
- Learning rate scheduler
- Add CNN depth/width presets for larger maze sizes
