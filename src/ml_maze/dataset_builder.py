from __future__ import annotations

import random
from collections import deque
from pathlib import Path

from ml_maze.common import ACTION_TO_DELTA, Grid
from ml_maze.data_models import DataSample, MazeDataset, SampleMeta
from ml_maze.maze_generator import generate_maze, in_bounds
from ml_maze.solver_dijkstra import next_step_by_dijkstra


def _distance_to_goal(grid: Grid) -> list[list[int]]:
    n = int(grid.shape[0])
    dist = [[-1 for _ in range(n)] for _ in range(n)]
    goal = (n - 1, n - 1)

    if int(grid[goal[0], goal[1]].item()) != 0:
        return dist

    queue: deque[tuple[int, int]] = deque([goal])
    dist[goal[0]][goal[1]] = 0

    while queue:
        x, y = queue.popleft()
        for dx, dy in ACTION_TO_DELTA.values():
            nx, ny = x + dx, y + dy
            if not in_bounds(nx, ny, n):
                continue
            if int(grid[nx, ny].item()) != 0 or dist[nx][ny] != -1:
                continue
            dist[nx][ny] = dist[x][y] + 1
            queue.append((nx, ny))

    return dist


def build_dataset(
    num_mazes: int,
    n: int,
    wall_prob: float,
    seed: int | None = None,
) -> MazeDataset:
    """Build supervised samples using maze generation + Dijkstra labels."""
    if num_mazes < 1:
        raise ValueError("num_mazes must be >= 1")

    rng = random.Random(seed)
    samples: list[DataSample] = []

    for maze_id in range(num_mazes):
        maze_seed = rng.randint(0, 2**31 - 1)
        grid = generate_maze(n=n, wall_prob=wall_prob, seed=maze_seed)
        dist = _distance_to_goal(grid)

        step_idx = 0
        for x in range(n):
            for y in range(n):
                if int(grid[x, y].item()) != 0:
                    continue
                if dist[x][y] <= 0:
                    # Skip goal itself (dist==0) and unreachable cells (dist==-1).
                    continue

                next_step = next_step_by_dijkstra(grid, (x, y))
                if next_step is None:
                    continue

                action, _ = next_step
                samples.append(
                    DataSample(
                        maze=grid.clone(),
                        pos=(x, y),
                        label=action,
                        meta=SampleMeta(
                            seed=maze_seed,
                            maze_id=maze_id,
                            step_idx=step_idx,
                            dist_to_goal=dist[x][y],
                        ),
                    )
                )
                step_idx += 1

    return MazeDataset(samples=samples)


def split_dataset_by_maze(
    dataset: MazeDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[MazeDataset, MazeDataset, MazeDataset]:
    """Split dataset by maze_id to avoid train/val/test leakage."""
    if not (0 < train_ratio < 1):
        raise ValueError("train_ratio must be in (0,1)")
    if not (0 <= val_ratio < 1):
        raise ValueError("val_ratio must be in [0,1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be < 1")

    maze_ids = sorted({sample.meta.maze_id for sample in dataset.samples})
    rng = random.Random(seed)
    rng.shuffle(maze_ids)

    total = len(maze_ids)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_ids = set(maze_ids[:train_count])
    val_ids = set(maze_ids[train_count : train_count + val_count])
    test_ids = set(maze_ids[train_count + val_count :])

    train_samples = [s for s in dataset.samples if s.meta.maze_id in train_ids]
    val_samples = [s for s in dataset.samples if s.meta.maze_id in val_ids]
    test_samples = [s for s in dataset.samples if s.meta.maze_id in test_ids]

    return (
        MazeDataset(samples=train_samples),
        MazeDataset(samples=val_samples),
        MazeDataset(samples=test_samples),
    )


def class_distribution(dataset: MazeDataset) -> dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for sample in dataset.samples:
        counts[sample.label] += 1
    return counts


def visualize(sample: DataSample, output_path: Path) -> None:
    """Render one sample into a plain-text grid visualization."""
    n = int(sample.maze.shape[0])
    grid_chars = [
        ["#" if int(sample.maze[x, y].item()) == 1 else "." for y in range(n)]
        for x in range(n)
    ]

    sx, sy = 0, 0
    gx, gy = n - 1, n - 1
    px, py = sample.pos

    grid_chars[sx][sy] = "S"
    grid_chars[gx][gy] = "G"
    grid_chars[px][py] = "P"

    action_to_arrow = {0: "^", 1: "v", 2: "<", 3: ">"}
    action_repr = action_to_arrow[sample.label]

    lines = [
        f"label={sample.label} ({action_repr})",
        f"pos={sample.pos}",
        (
            "meta="
            f"seed:{sample.meta.seed}, "
            f"maze_id:{sample.meta.maze_id}, "
            f"step_idx:{sample.meta.step_idx}, "
            f"dist_to_goal:{sample.meta.dist_to_goal}"
        ),
        "",
    ]
    lines.extend("".join(row) for row in grid_chars)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_dataset_json(dataset: MazeDataset, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")


def build_dataset_sample_output(
    output_dir: Path = Path("output/dataset_sample"),
    num_mazes: int = 10,
    n: int = 8,
    wall_prob: float = 0.25,
    seed: int = 42,
) -> MazeDataset:
    """Build a sample dataset and write artifacts under output/dataset_sample."""
    dataset = build_dataset(
        num_mazes=num_mazes,
        n=n,
        wall_prob=wall_prob,
        seed=seed,
    )

    save_dataset_json(dataset, output_dir / "dataset.json")

    for idx, sample in enumerate(dataset.samples[:3]):
        visualize(sample, output_dir / f"sample_{idx}.txt")

    return dataset


def main():
    # visualize one sample dataset output
    build_dataset_sample_output()


if __name__ == "__main__":
    main()
