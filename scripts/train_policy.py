from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml_maze.dataset_builder import build_dataset, split_dataset_by_maze
from ml_maze.train_loop import train_policy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train maze policy model.")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--num-mazes", type=int, default=1)
    parser.add_argument("--wall-prob", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("output/checkpoints"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset = build_dataset(
        num_mazes=args.num_mazes,
        n=args.n,
        wall_prob=args.wall_prob,
        seed=args.seed,
    )
    # train_ds, val_ds, _ = split_dataset_by_maze(dataset, seed=args.seed)
    train_ds, val_ds = dataset, dataset
    # save the datasets[0]'s maze to a file for visualization
    maze = val_ds.samples[0].maze.cpu().numpy().astype(int).tolist()
    # save the maze to a json file
    file_path = "output/inference/sample_grid.json"
    with open(file_path, "w") as f:
        import json

        json.dump(maze, f, indent=2)

    result = train_policy(
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )

    last = result.history[-1]
    print(
        "train done | "
        f"best_val_acc={result.best_val_acc:.4f} | "
        f"last_train_loss={last['train_loss']:.4f} | "
        f"last_val_loss={last['val_loss']:.4f} | "
        f"checkpoint={result.checkpoint_path}"
    )


if __name__ == "__main__":
    main()
