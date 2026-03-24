from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml_maze.dataset_builder import build_dataset, split_dataset_by_maze
from ml_maze.models import CNNPolicy
from ml_maze.train_loop import MazePolicyTorchDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate maze policy model.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("output/checkpoints/best_policy.pt"),
    )
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--num-mazes", type=int, default=200)
    parser.add_argument("--wall-prob", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        default="test",
        help="Which split to evaluate against.",
    )
    return parser.parse_args()


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for maze, pos, labels in loader:
            maze = maze.to(device)
            pos = pos.to(device)
            labels = labels.to(device)

            logits = model(maze, pos)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_count += labels.size(0)

    if total_count == 0:
        return 0.0, 0.0

    return total_loss / total_count, total_correct / total_count


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    dataset = build_dataset(
        num_mazes=args.num_mazes,
        n=args.n,
        wall_prob=args.wall_prob,
        seed=args.seed,
    )
    train_ds, val_ds, test_ds = split_dataset_by_maze(dataset, seed=args.seed)

    eval_ds = val_ds if args.split == "val" else test_ds
    if not eval_ds.samples:
        raise ValueError("selected evaluation split is empty")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_n = int(ckpt.get("n", args.n))

    model = CNNPolicy(n=model_n)
    model.load_state_dict(ckpt["model_state_dict"])
    dev = torch.device(args.device)
    model = model.to(dev)

    loader = DataLoader(
        MazePolicyTorchDataset(eval_ds),
        batch_size=args.batch_size,
        shuffle=False,
    )
    loss, acc = _evaluate(model, loader, dev)

    print(
        "validate done | "
        f"split={args.split} | "
        f"loss={loss:.4f} | "
        f"acc={acc:.4f} | "
        f"samples={len(eval_ds.samples)} | "
        f"checkpoint={args.checkpoint}"
    )


if __name__ == "__main__":
    main()
