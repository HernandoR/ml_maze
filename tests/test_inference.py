from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from ml_maze.inference import (
    infer_trajectory,
    load_grid,
    render_trajectory,
    save_inference_json,
    validate_grid,
)


class RightThenDownModel(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        b = pos_tensor.shape[0]
        logits = torch.zeros((b, 4), dtype=torch.float32, device=pos_tensor.device)
        for i in range(b):
            y = int(pos_tensor[i, 1].item())
            action = 3 if y < self.n - 1 else 1
            logits[i, action] = 10.0
        return logits


class AlwaysRightModel(nn.Module):
    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        b = pos_tensor.shape[0]
        logits = torch.zeros((b, 4), dtype=torch.float32, device=pos_tensor.device)
        logits[:, 3] = 10.0
        return logits


class DownUpLoopModel(nn.Module):
    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        b = pos_tensor.shape[0]
        logits = torch.zeros((b, 4), dtype=torch.float32, device=pos_tensor.device)
        for i in range(b):
            x = int(pos_tensor[i, 0].item())
            action = 1 if x == 0 else 0
            logits[i, action] = 10.0
        return logits


class RightPreferredFallbackModel(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        b = pos_tensor.shape[0]
        logits = torch.full(
            (b, 4), -10.0, dtype=torch.float32, device=pos_tensor.device
        )
        for i in range(b):
            y = int(pos_tensor[i, 1].item())
            if y < self.n - 1:
                logits[i, 3] = 10.0
                logits[i, 1] = 9.0
            else:
                logits[i, 1] = 10.0
                logits[i, 3] = 9.0
        return logits


def test_infer_reaches_goal_on_open_grid() -> None:
    grid = torch.zeros((4, 4), dtype=torch.int64)
    result = infer_trajectory(RightThenDownModel(n=4), grid)

    assert result.status == "reached_goal"
    assert result.trajectory[0] == (0, 0)
    assert result.trajectory[-1] == (3, 3)


def test_infer_blocked_by_wall() -> None:
    grid = torch.zeros((4, 4), dtype=torch.int64)
    grid[0, 1] = 1
    grid[1, 0] = 1
    result = infer_trajectory(AlwaysRightModel(), grid)

    assert result.status == "blocked"
    assert result.trajectory == [(0, 0)]


def test_infer_falls_back_to_next_valid_action() -> None:
    grid = torch.zeros((4, 4), dtype=torch.int64)
    grid[0, 1] = 1
    result = infer_trajectory(RightPreferredFallbackModel(n=4), grid)

    assert result.status == "reached_goal"
    assert result.trajectory[:2] == [(0, 0), (1, 0)]


def test_infer_detects_loop() -> None:
    grid = torch.zeros((4, 4), dtype=torch.int64)
    result = infer_trajectory(DownUpLoopModel(), grid)

    assert result.status == "loop_detected"
    assert result.trajectory[:3] == [(0, 0), (1, 0), (0, 0)]


def test_validate_grid_rejects_invalid_grid() -> None:
    bad = torch.tensor([[0, 0], [1, 2]], dtype=torch.int64)
    try:
        validate_grid(bad)
        raise AssertionError("validate_grid should fail on invalid values")
    except ValueError:
        pass


def test_load_and_render_and_save(tmp_path: Path) -> None:
    grid_file = tmp_path / "grid.json"
    grid_file.write_text(
        json.dumps([[0, 0, 0], [0, 1, 0], [0, 0, 0]]), encoding="utf-8"
    )

    grid = load_grid(grid_file)
    result = infer_trajectory(RightThenDownModel(n=3), grid)

    txt_out = tmp_path / "traj.txt"
    json_out = tmp_path / "traj.json"
    render_trajectory(grid, result, txt_out)
    save_inference_json(result, json_out)

    assert txt_out.exists()
    assert json_out.exists()
    txt = txt_out.read_text(encoding="utf-8")
    assert "status=" in txt
    assert "trajectory=" in txt
