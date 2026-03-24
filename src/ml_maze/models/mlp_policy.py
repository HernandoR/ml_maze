from __future__ import annotations

import torch
from torch import nn


class MLPPolicy(nn.Module):
    """Simple MLP policy: flatten maze + pos encoding -> 4 action logits."""

    def __init__(
        self,
        n: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n < 2:
            raise ValueError("n must be >= 2")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.n = n
        input_dim = n * n + 2

        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, 4))
        self.net = nn.Sequential(*layers)

    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        if maze_tensor.ndim == 2:
            maze_tensor = maze_tensor.unsqueeze(0)
        if pos_tensor.ndim == 1:
            pos_tensor = pos_tensor.unsqueeze(0)

        batch_size = maze_tensor.shape[0]
        maze_flat = maze_tensor.reshape(batch_size, -1).float()

        # Normalize coordinates into [0,1] to stabilize optimization across sizes.
        pos_norm = pos_tensor.float() / max(self.n - 1, 1)
        x = torch.cat([maze_flat, pos_norm], dim=1)
        return self.net(x)
