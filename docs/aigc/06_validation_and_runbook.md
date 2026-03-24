# Phase 6: Validation and Runbook

## Quality Gates

Run in this order:

1. `uv sync`
2. `just lint`
3. `just format`
4. `just type-check`
5. `just test`

## End-to-End Checklist

- Maze generation returns solvable grids
- Dijkstra solver returns deterministic next step
- Dataset labels are consistent with solver
- Training script finishes and saves checkpoint
- Inference script outputs trajectory and visualization artifacts
- Metrics/logs are produced

## Minimal Execution Example

```bash
uv run python scripts/train_policy.py \
  --n 8 \
  --num-mazes 200 \
  --epochs 2 \
  --batch-size 64 \
  --lr 1e-3 \
  --seed 42

uv run python scripts/validate_policy.py \
  --checkpoint output/checkpoints/best_policy.pt \
  --n 8 \
  --num-mazes 200 \
  --seed 42 \
  --split test

uv run python scripts/infer_policy.py \
  --checkpoint output/checkpoints/best_policy.pt \
  --grid-file output/inference/sample_grid.json \
  --device cpu
```

Expected validation output fields:

- `split`
- `loss`
- `acc`
- `samples`
- `checkpoint`

Expected inference output fields:

- `status`
- `steps`
- `trajectory`
- `text`
- `json`

## Debug Playbook

1. If dataset is empty:

- decrease `wall_prob`
- increase `max_retry`
- verify reachability checker

2. If labels look wrong:

- validate tie-break priority order
- check action-id mapping consistency everywhere

3. If training does not learn:

- verify feature construction (`maze + pos`)
- inspect class imbalance and loss setup
- reduce task difficulty (smaller N, lower wall density)

4. If validation cannot load checkpoint:

- verify checkpoint path exists
- verify model architecture matches checkpoint metadata (`n`)
- rerun train script with the same project code version

5. If inference trajectory is invalid:

- verify grid format is square and 0/1 encoded
- verify start `(0,0)` and goal `(N-1,N-1)` are free
- verify checkpoint and grid size match (`n`)

## Definition of Done

- All tests pass
- Quality gates pass
- End-to-end run completes
- docs/aigc content is aligned with implementation
