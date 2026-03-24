from __future__ import annotations

from pathlib import Path

from ml_maze.dataset_builder import build_dataset, split_dataset_by_maze
from ml_maze.models import CNNPolicy
from ml_maze.train_loop import train_policy


def test_cnn_forward_supports_bnn_input() -> None:
    import torch

    model = CNNPolicy(n=8)
    maze = torch.zeros((4, 8, 8), dtype=torch.float32)
    pos = torch.tensor([[0, 0], [1, 2], [3, 4], [7, 7]], dtype=torch.float32)

    logits = model(maze, pos)

    assert tuple(logits.shape) == (4, 4)


def test_train_policy_smoke(tmp_path: Path) -> None:
    dataset = build_dataset(num_mazes=20, n=8, wall_prob=0.2, seed=123)
    train_ds, val_ds, _ = split_dataset_by_maze(dataset, seed=123)

    result = train_policy(
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=2,
        batch_size=32,
        lr=1e-3,
        seed=123,
        device="cpu",
        checkpoint_dir=tmp_path / "ckpt",
    )

    assert len(result.history) == 2
    assert result.checkpoint_path.exists()
    assert 0.0 <= result.best_val_acc <= 1.0
