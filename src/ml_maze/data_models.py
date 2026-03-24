from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
import torch

from ml_maze.common import Grid


class SampleMeta(BaseModel):
    seed: int
    maze_id: int
    step_idx: int
    dist_to_goal: int


class DataSample(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    maze: Grid
    pos: tuple[int, int]
    label: int = Field(ge=0, le=3)
    meta: SampleMeta

    @field_validator("maze")
    @classmethod
    def _validate_maze(cls, maze: Grid) -> Grid:
        if not isinstance(maze, torch.Tensor):
            raise ValueError("maze must be a torch.Tensor")
        if maze.ndim != 2:
            raise ValueError("maze must be 2D")

        n = int(maze.shape[0])
        m = int(maze.shape[1])
        if n == 0:
            raise ValueError("maze must be non-empty")
        if m != n:
            raise ValueError("maze must be square")

        if not torch.all((maze == 0) | (maze == 1)).item():
            raise ValueError("maze values must be 0 or 1")

        return maze

    @model_validator(mode="after")
    def _validate_pos_on_free_cell(self) -> DataSample:
        n = int(self.maze.shape[0])
        x, y = self.pos
        if not (0 <= x < n and 0 <= y < n):
            raise ValueError("pos must be in maze bounds")
        if int(self.maze[x, y].item()) != 0:
            raise ValueError("pos must be on a free cell")
        return self

    @field_serializer("maze", when_used="json")
    def _serialize_maze(self, maze: Grid) -> list[list[int]]:
        return maze.tolist()


class MazeDataset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    samples: list[DataSample] = Field(default_factory=list)
