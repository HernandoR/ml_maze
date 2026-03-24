from __future__ import annotations

import torch
from torch import nn


class CNNPolicy(nn.Module):
    """CNN policy using maze input shaped [B, N, N]."""

    def __init__(self, n: int, hidden_dim: int = 128, channels: int = 32) -> None:
        super().__init__()
        if n < 2:
            raise ValueError("n must be >= 2")

        self.n = n
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Linear(channels + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self, maze_tensor: torch.Tensor, pos_tensor: torch.Tensor
    ) -> torch.Tensor:
        if maze_tensor.ndim == 2:
            maze_tensor = maze_tensor.unsqueeze(0)
        if maze_tensor.ndim != 3:
            raise ValueError("maze_tensor must have shape [B,N,N] or [N,N]")

        if pos_tensor.ndim == 1:
            pos_tensor = pos_tensor.unsqueeze(0)

        x = maze_tensor.float().unsqueeze(1)  # [B,1,N,N]
        feat = self.encoder(x).flatten(start_dim=1)

        pos_norm = pos_tensor.float() / max(self.n - 1, 1)
        merged = torch.cat([feat, pos_norm], dim=1)
        return self.head(merged)
