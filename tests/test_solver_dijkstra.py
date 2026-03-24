from __future__ import annotations

import pytest

from ml_maze.solver_dijkstra import next_step_by_dijkstra


def test_open_grid_prefers_default_tie_break_right_first() -> None:
    grid = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]

    result = next_step_by_dijkstra(grid, (0, 0))

    assert result == (3, (0, 1))


def test_open_grid_respects_custom_tie_break() -> None:
    grid = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]

    result = next_step_by_dijkstra(grid, (0, 0), tie_break=(1, 3, 2, 0))

    assert result == (1, (1, 0))


def test_blocked_position_returns_none() -> None:
    grid = [
        [0, 0, 0],
        [1, 1, 1],
        [0, 0, 0],
    ]

    assert next_step_by_dijkstra(grid, (1, 1)) is None


def test_pos_at_goal_returns_none() -> None:
    grid = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]

    assert next_step_by_dijkstra(grid, (2, 2)) is None


def test_unreachable_position_returns_none() -> None:
    grid = [
        [0, 1, 0],
        [1, 0, 1],
        [0, 1, 0],
    ]

    assert next_step_by_dijkstra(grid, (0, 0)) is None


def test_invalid_grid_raises() -> None:
    with pytest.raises(ValueError):
        next_step_by_dijkstra([[0, 1], [0]], (0, 0))


def test_out_of_bounds_pos_raises() -> None:
    grid = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]

    with pytest.raises(ValueError):
        next_step_by_dijkstra(grid, (3, 0))


def test_invalid_tie_break_raises() -> None:
    grid = [
        [0, 0],
        [0, 0],
    ]

    with pytest.raises(ValueError):
        next_step_by_dijkstra(grid, (0, 0), tie_break=(3, 1, 0, 0))
