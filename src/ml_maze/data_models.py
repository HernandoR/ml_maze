from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator

from ml_maze.common import Grid


class SampleMeta(BaseModel):
    seed: int
    maze_id: int
    step_idx: int
    dist_to_goal: int


class DataSample(BaseModel):
    maze: Grid
    pos: tuple[int, int]
    label: int = Field(ge=0, le=3)
    meta: SampleMeta

    @field_validator("maze")
    @classmethod
    def _validate_maze(cls, maze: Grid) -> Grid:
        if not maze:
            raise ValueError("maze must be non-empty")

        n = len(maze)
        if any(len(row) != n for row in maze):
            raise ValueError("maze must be square")

        for row in maze:
            for cell in row:
                if cell not in (0, 1):
                    raise ValueError("maze values must be 0 or 1")

        return maze

    @model_validator(mode="after")
    def _validate_pos_on_free_cell(self) -> DataSample:
        n = len(self.maze)
        x, y = self.pos
        if not (0 <= x < n and 0 <= y < n):
            raise ValueError("pos must be in maze bounds")
        if self.maze[x][y] != 0:
            raise ValueError("pos must be on a free cell")
        return self


class MazeDataset(BaseModel):
    samples: list[DataSample] = Field(default_factory=list)
