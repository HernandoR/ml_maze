# Phase 5: Inference and Trajectory Visualization

## Objective

Add an inference script that:

- Accepts a maze grid
- Uses top-left `(0,0)` as start
- Uses bottom-right `(N-1,N-1)` as end
- Predicts one action per step with the trained policy
- Produces a full trajectory line until success/failure
- Visualizes the trajectory result

## Implemented Components

1. Script: `scripts/infer_policy.py`
2. Core module: `src/ml_maze/inference.py`
3. Tests: `tests/test_inference.py`

## Input/Output Contract

### CLI Input

- `--checkpoint`: trained model file path
- `--grid-file`: path to a grid json/txt
- Optional: `--max-steps` (default `N*N*4`)
- Optional: `--device` (`cpu`/`cuda`)
- Optional: `--output-dir` (default `output/inference`)

Grid format constraints:

- 2D square matrix
- values in `{0,1}` where `0` is free and `1` is wall
- start `(0,0)` and end `(N-1,N-1)` must be free

### Output

- Printed trajectory list: `[(x0,y0), (x1,y1), ...]`
- Status: `reached_goal` / `blocked` / `loop_detected` / `max_steps_exceeded`
- Visualization file in `output/inference/`:
  - overlay with start `S`, goal `G`, path `*`, wall `#`, free `.`
- JSON file with `status`, `reached_goal`, `num_steps`, `trajectory`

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

## Visualization

Text artifact includes:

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

## Implemented Functions

- `validate_grid(grid) -> int`
- `load_grid(path) -> torch.Tensor`
- `infer_trajectory(model, grid, max_steps, device) -> InferenceResult`
- `run_inference_from_checkpoint(checkpoint_path, grid, max_steps, device) -> InferenceResult`
- `render_trajectory(grid, result, output_path, checkpoint_path) -> None`
- `save_inference_json(result, output_path) -> None`

## Test Coverage

1. Open grid reaches goal.
2. Predicted move into wall yields `blocked`.
3. Oscillating policy yields `loop_detected`.
4. Invalid grid values fail validation.
5. Visualization and JSON artifacts are generated.

## CLI Example

```bash
uv run python scripts/infer_policy.py \
  --checkpoint output/checkpoints/best_policy.pt \
  --grid-file output/inference/sample_grid.json \
  --max-steps 128 \
  --device cpu \
  --output-dir output/inference
```

## Acceptance Criteria

- Script runs end-to-end from checkpoint + grid input.
- Trajectory is deterministic for fixed model/grid.
- Visualization artifact is generated.
- JSON and text outputs are both generated.
- Tests for major failure modes pass.
