from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from ml_maze.common import ACTION_TO_DELTA, Grid
from ml_maze.maze_generator import generate_maze
from ml_maze.models import CNNPolicy

InferenceStatus = Literal[
    "reached_goal",
    "blocked",
    "loop_detected",
    "max_steps_exceeded",
]


@dataclass
class InferenceResult:
    trajectory: list[tuple[int, int]]
    status: InferenceStatus

    @property
    def reached_goal(self) -> bool:
        return self.status == "reached_goal"

    @property
    def num_steps(self) -> int:
        return max(0, len(self.trajectory) - 1)


def validate_grid(grid: Grid) -> int:
    if not isinstance(grid, torch.Tensor):
        raise ValueError("grid must be a torch.Tensor")
    if grid.ndim != 2:
        raise ValueError("grid must be 2D")

    n = int(grid.shape[0])
    m = int(grid.shape[1])
    if n == 0:
        raise ValueError("grid must be non-empty")
    if n != m:
        raise ValueError("grid must be square")

    if not torch.all((grid == 0) | (grid == 1)).item():
        raise ValueError("grid values must be 0 or 1")

    if int(grid[0, 0].item()) != 0:
        raise ValueError("start cell (0,0) must be free")
    if int(grid[n - 1, n - 1].item()) != 0:
        raise ValueError("goal cell (n-1,n-1) must be free")

    return n


def _parse_text_grid(text: str) -> list[list[int]]:
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError("grid text is empty")

    parsed: list[list[int]] = []
    for line in rows:
        if " " in line or "," in line:
            normalized = line.replace(",", " ")
            values = [int(x) for x in normalized.split()]
        else:
            values = [int(ch) for ch in line]
        parsed.append(values)

    return parsed


def load_grid(path: Path) -> Grid:
    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = _parse_text_grid(text)

    grid = torch.tensor(data, dtype=torch.int64)
    validate_grid(grid)
    return grid


def infer_trajectory(
    model: nn.Module,
    grid: Grid,
    max_steps: int | None = None,
    device: str = "cpu",
) -> InferenceResult:
    n = validate_grid(grid)
    limit = max_steps if max_steps is not None else n * n * 4
    if limit < 1:
        raise ValueError("max_steps must be >= 1")

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    current = (0, 0)
    goal = (n - 1, n - 1)
    trajectory = [current]
    visited = {current}

    if current == goal:
        return InferenceResult(trajectory=trajectory, status="reached_goal")

    maze_batch = grid.to(dev).unsqueeze(0)

    with torch.no_grad():
        for _ in range(limit):
            pos_tensor = torch.tensor([current], dtype=torch.float32, device=dev)
            logits = model(maze_batch, pos_tensor)
            ranked_actions = torch.argsort(logits[0], descending=True).tolist()

            next_pos: tuple[int, int] | None = None
            for action in ranked_actions:
                if action not in ACTION_TO_DELTA:
                    continue

                dx, dy = ACTION_TO_DELTA[action]
                nx, ny = current[0] + dx, current[1] + dy

                if not (0 <= nx < n and 0 <= ny < n):
                    continue
                if int(grid[nx, ny].item()) == 1:
                    continue

                next_pos = (nx, ny)
                break

            if next_pos is None:
                return InferenceResult(trajectory=trajectory, status="blocked")

            trajectory.append(next_pos)

            if next_pos == goal:
                return InferenceResult(trajectory=trajectory, status="reached_goal")
            if next_pos in visited:
                return InferenceResult(trajectory=trajectory, status="loop_detected")

            visited.add(next_pos)
            current = next_pos

    return InferenceResult(trajectory=trajectory, status="max_steps_exceeded")


def render_trajectory(
    grid: Grid,
    result: InferenceResult,
    output_path: Path,
    checkpoint_path: Path | None = None,
) -> None:
    n = validate_grid(grid)

    chars = [
        ["#" if int(grid[x, y].item()) == 1 else "." for y in range(n)]
        for x in range(n)
    ]

    for x, y in result.trajectory[1:-1]:
        chars[x][y] = "*"

    sx, sy = result.trajectory[0]
    gx, gy = (n - 1, n - 1)
    chars[sx][sy] = "S"
    chars[gx][gy] = "G"

    line = "->".join(f"({x},{y})" for x, y in result.trajectory)
    lines = [
        f"status={result.status}",
        f"steps={result.num_steps}",
        f"checkpoint={checkpoint_path if checkpoint_path is not None else 'N/A'}",
        f"trajectory={line}",
        "",
    ]
    lines.extend("".join(row) for row in chars)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_inference_json(result: InferenceResult, output_path: Path) -> None:
    payload = {
        "status": result.status,
        "reached_goal": result.reached_goal,
        "num_steps": result.num_steps,
        "trajectory": [list(pos) for pos in result.trajectory],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_inference_from_checkpoint(
    checkpoint_path: Path,
    grid: Grid,
    max_steps: int | None = None,
    device: str = "cpu",
) -> InferenceResult:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    n = int(checkpoint.get("n", grid.shape[0]))

    if n != int(grid.shape[0]):
        raise ValueError(
            f"grid size ({int(grid.shape[0])}) does not match checkpoint n ({n})"
        )

    model = CNNPolicy(n=n, hidden_dim=1024, channels=64)
    model.load_state_dict(checkpoint["model_state_dict"])

    return infer_trajectory(model=model, grid=grid, max_steps=max_steps, device=device)


def main():
    # This main function is just for quick manual testing and demonstration.

    # grid = generate_maze(8, wall_prob=0.2, seed=42, max_retry=1000)
    # load the grid from the sample_grid.json generated by train_policy.py
    grid_path = Path("output/inference/sample_grid.json")
    grid = load_grid(grid_path)
    checkpoint_path = Path("output/checkpoints/best_policy.pt")
    result = run_inference_from_checkpoint(
        checkpoint_path=checkpoint_path,
        grid=grid,
        max_steps=2000,
        device="cpu",
    )
    print(result)


if __name__ == "__main__":
    main()
