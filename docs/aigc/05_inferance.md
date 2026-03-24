# Phase 5: Inference and Trajectory Visualization Plan

## Objective

Add an inference script that:

- Accepts a maze grid
- Uses top-left `(0,0)` as start
- Uses bottom-right `(N-1,N-1)` as end
- Predicts one action per step with the trained policy
- Produces a full trajectory line until success/failure
- Visualizes the trajectory result

## Scope

In this phase we will implement:

1. A standalone script: `scripts/infer_policy.py`
2. Grid parsing from file/string input
3. Step-by-step policy inference loop
4. Trajectory text output and visualization artifact
5. Basic tests for inference behavior

Out of scope:

- UI/web visualization
- Beam search or lookahead planning
- Re-training model in this phase

## Input/Output Contract

### Input

- `--checkpoint`: trained model file path
- `--grid-file`: path to a grid json/txt
- Optional: `--max-steps` (default `N*N*4`)
- Optional: `--device` (`cpu`/`cuda`)

Grid format constraints:

- 2D square matrix
- values in `{0,1}` where `0` is free and `1` is wall
- start `(0,0)` and end `(N-1,N-1)` must be free

### Output

- Printed trajectory list: `[(x0,y0), (x1,y1), ...]`
- Status: `reached_goal` / `blocked` / `loop_detected` / `max_steps_exceeded`
- Visualization file in `output/inference/`:
  - overlay with start `S`, goal `G`, path `*`, wall `#`, free `.`

## Inference Algorithm

1. Load checkpoint and reconstruct model.
2. Load and validate grid tensor.
3. Initialize:

- `pos = (0,0)`
- `trajectory = [pos]`
- `visited = {pos}`

4. For each step up to `max_steps`:

- If `pos == goal`: success and stop.
- Run model on current `(grid, pos)`.
- Pick action by argmax over logits.
- Convert action via `ACTION_TO_DELTA`.
- Compute `next_pos`.
- If out-of-bounds or wall:
  - mark `blocked`, stop.
- Append `next_pos` to trajectory.
- If `next_pos` already in visited:
  - mark `loop_detected`, stop.
- Update state and continue.

5. If loop ends by step limit:

- mark `max_steps_exceeded`.

## Visualization Plan

Generate plain text artifact:

- Header: checkpoint, status, steps
- Trajectory line: `[(0,0)->(0,1)->...]`
- Grid overlay:
  - `#` wall
  - `.` free
  - `S` start
  - `G` goal
  - `*` trajectory cells (excluding S/G)

Optional secondary output:

- machine-readable json with fields:
  - `trajectory`
  - `status`
  - `num_steps`
  - `reached_goal`

## Suggested Functions

- `load_grid(path) -> torch.Tensor`
- `infer_trajectory(model, grid, max_steps) -> InferenceResult`
- `render_trajectory(grid, trajectory, output_path, status) -> None`
- `save_inference_json(result, output_path) -> None`

## Test Plan

1. Valid simple open grid should reach goal.
2. Wall in front should produce `blocked`.
3. Oscillation policy should produce `loop_detected`.
4. Invalid grid input should raise clear error.
5. Visualization file should be created and contain status + trajectory.

## CLI Example

```bash
uv run python scripts/infer_policy.py \
  --checkpoint output/checkpoints/best_policy.pt \
  --grid-file output/inference/sample_grid.json \
  --max-steps 128 \
  --device cpu
```

## Acceptance Criteria

- Script runs end-to-end from checkpoint + grid input.
- Trajectory is deterministic for fixed model/grid.
- Visualization artifact is generated.
- Tests for major failure modes pass.
