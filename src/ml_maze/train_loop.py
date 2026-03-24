from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml_maze.data_models import DataSample, MazeDataset
from ml_maze.models import CNNPolicy

ModelFactory = Callable[[int], nn.Module]


@dataclass
class TrainResult:
    checkpoint_path: Path
    best_val_acc: float
    history: list[dict[str, float]]


class MazePolicyTorchDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(self, dataset: MazeDataset) -> None:
        self.samples: list[DataSample] = dataset.samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        maze = sample.maze.to(torch.float32)
        pos = torch.tensor(sample.pos, dtype=torch.float32)
        label = torch.tensor(sample.label, dtype=torch.long)
        return maze, pos, label


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infer_n(dataset: MazeDataset) -> int:
    if not dataset.samples:
        raise ValueError("dataset must contain at least one sample")
    return int(dataset.samples[0].maze.shape[0])


def _evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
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


def train_policy(
    train_ds: MazeDataset,
    val_ds: MazeDataset,
    model_factory: ModelFactory | None = None,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cpu",
    checkpoint_dir: Path = Path("output/checkpoints"),
) -> TrainResult:
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if lr <= 0:
        raise ValueError("lr must be > 0")
    if not train_ds.samples:
        raise ValueError("train_ds cannot be empty")
    if not val_ds.samples:
        raise ValueError("val_ds cannot be empty")

    _set_seed(seed)

    n = _infer_n(train_ds)
    if model_factory is None:
        model = CNNPolicy(n=n, hidden_dim=1024, channels=64)
    else:
        model = model_factory(n)

    dev = torch.device(device)
    model = model.to(dev)

    logger.info(
        "Start training: model={}, n={}, train_samples={}, val_samples={}, epochs={}, batch_size={}, lr={}, device={}",
        model.__class__.__name__,
        n,
        len(train_ds.samples),
        len(val_ds.samples),
        epochs,
        batch_size,
        lr,
        dev,
    )

    train_loader = DataLoader(
        MazePolicyTorchDataset(train_ds),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MazePolicyTorchDataset(val_ds),
        batch_size=batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict[str, float]] = []
    best_val_acc = -1.0
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "best_policy.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for maze, pos, labels in train_loader:
            maze = maze.to(dev)
            pos = pos.to(dev)
            labels = labels.to(dev)

            optimizer.zero_grad(set_to_none=True)
            logits = model(maze, pos)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_count += labels.size(0)

        train_loss = total_loss / total_count
        train_acc = total_correct / total_count
        val_loss, val_acc = _evaluate(model, val_loader, criterion, dev)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        logger.info(
            "Epoch {}/{} | train_loss={:.4f} train_acc={:.4f} val_loss={:.4f} val_acc={:.4f}",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "n": n,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                checkpoint_path,
            )
            logger.info(
                "New best checkpoint saved: path={}, epoch={}, val_acc={:.4f}",
                checkpoint_path,
                epoch,
                val_acc,
            )

    logger.info(
        "Training completed: best_val_acc={:.4f}, checkpoint={}",
        best_val_acc,
        checkpoint_path,
    )

    return TrainResult(
        checkpoint_path=checkpoint_path,
        best_val_acc=best_val_acc,
        history=history,
    )
