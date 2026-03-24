# Phase 3: Dataset and Labeling Spec

## Objective

Build supervised samples using the maze generator + Dijkstra policy.

## Sample Schema

```python
from pydantic import BaseModel, Field


class SampleMeta(BaseModel):
  seed: int
  maze_id: int
  step_idx: int
  dist_to_goal: int


class DataSample(BaseModel):
  maze: list[list[int]]
  pos: tuple[int, int]
  label: int = Field(ge=0, le=3)
  meta: SampleMeta


class MazeDataset(BaseModel):
  samples: list[DataSample]
```

## Data Building Strategy

1. Generate solvable maze.
2. Pick valid source positions:

- Option A: all free cells that can reach goal
- Option B: only cells on one sampled shortest path

3. For each position, call `next_step_by_dijkstra` to get label.
4. Skip positions where solver returns `None`.
5. Append sample to dataset.

## Splitting

- Train/Val/Test = 80/10/10 (or 70/15/15)
- Split by `maze_id` to avoid leakage

## Class Distribution

- Track action counts for 4 classes
- Report imbalance ratio
- Optional: compute class weights for loss

## API Draft

```python
def build_dataset(
    num_mazes: int,
    n: int,
    wall_prob: float,
    seed: int | None = None,
) -> MazeDataset:
    ...
```

## visualization

visualize a datasample through vis api

```python
def visualize(
    sample:DataSample,
    output_path: Path
): ...

```

add a sample of build a 10 sampled dataset, output a new build dataset in output/dataset_sample.

## Validation Checks

- Every sample is validated through `DataSample`
- `label` is constrained by Pydantic (`0 <= label <= 3`)
- `pos` is free in corresponding maze
- Reproducible when seed is fixed

## Tests

- Non-empty dataset for normal configs
- Stable sample count for fixed seed/config
- No invalid labels
- No leakage across splits (maze_id disjoint)
