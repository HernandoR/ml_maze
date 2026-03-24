from __future__ import annotations

import torch

Grid = torch.Tensor

# Action ids: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
ACTION_TO_DELTA: dict[int, tuple[int, int]] = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}
