from __future__ import annotations

from heapq import heappop, heappush
from math import inf

import torch

from ml_maze.common import ACTION_TO_DELTA, Grid
from ml_maze.maze_generator import in_bounds


def _validate_grid(grid: Grid) -> int:
    if not isinstance(grid, torch.Tensor):
        raise ValueError("grid must be a torch.Tensor")
    if grid.ndim != 2:
        raise ValueError("grid must be 2D")

    n = int(grid.shape[0])
    m = int(grid.shape[1])
    if n == 0:
        raise ValueError("grid must be non-empty")
    if m != n:
        raise ValueError("grid must be square")

    if not torch.all((grid == 0) | (grid == 1)).item():
        raise ValueError("grid values must be 0 or 1")

    if int(grid[n - 1, n - 1].item()) != 0:
        raise ValueError("goal cell must be free (0)")

    return n


def _validate_tie_break(tie_break: tuple[int, ...]) -> None:
    if len(tie_break) != 4 or set(tie_break) != {0, 1, 2, 3}:
        raise ValueError("tie_break must be a permutation of (0,1,2,3)")


def _dijkstra_dist_to_goal(grid: Grid) -> list[list[float]]:
    n = len(grid)
    goal = (n - 1, n - 1)

    dist: list[list[float]] = [[inf for _ in range(n)] for _ in range(n)]
    pq: list[tuple[float, int, int]] = []

    dist[goal[0]][goal[1]] = 0.0
    heappush(pq, (0.0, goal[0], goal[1]))

    while pq:
        d, x, y = heappop(pq)
        if d > dist[x][y]:
            continue

        for dx, dy in ACTION_TO_DELTA.values():
            nx, ny = x + dx, y + dy
            if not in_bounds(nx, ny, n) or int(grid[nx, ny].item()) != 0:
                continue

            nd = d + 1.0
            if nd < dist[nx][ny]:
                dist[nx][ny] = nd
                heappush(pq, (nd, nx, ny))

    return dist


def next_step_by_dijkstra(
    grid: Grid,
    pos: tuple[int, int],
    tie_break: tuple[int, ...] = (3, 1, 2, 0),
) -> tuple[int, tuple[int, int]] | None:
    """Return next action and next position on a shortest path toward goal.

    Returns None when:
    - pos is already at goal
    - pos is on a wall
    - goal is unreachable from pos
    """
    n = _validate_grid(grid)
    _validate_tie_break(tie_break)

    x, y = pos
    if not in_bounds(x, y, n):
        raise ValueError("pos must be in bounds")

    goal = (n - 1, n - 1)
    if pos == goal:
        return None

    if int(grid[x, y].item()) != 0:
        return None

    dist = _dijkstra_dist_to_goal(grid)
    if dist[x][y] == inf:
        return None

    best_action: int | None = None
    best_next: tuple[int, int] | None = None
    best_total_dist = inf

    for action in tie_break:
        dx, dy = ACTION_TO_DELTA[action]
        nx, ny = x + dx, y + dy
        if not in_bounds(nx, ny, n) or int(grid[nx, ny].item()) != 0:
            continue

        total_dist = 1.0 + dist[nx][ny]
        if total_dist < best_total_dist:
            best_total_dist = total_dist
            best_action = action
            best_next = (nx, ny)

    if best_action is None or best_next is None or best_total_dist == inf:
        return None

    return best_action, best_next
