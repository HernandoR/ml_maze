from __future__ import annotations

from pathlib import Path

import torch

from ml_maze.dataset_builder import (
    build_dataset,
    build_dataset_sample_output,
    class_distribution,
    split_dataset_by_maze,
    visualize,
)


def test_build_dataset_non_empty_for_normal_config() -> None:
    dataset = build_dataset(num_mazes=6, n=8, wall_prob=0.25, seed=42)

    assert len(dataset.samples) > 0


def test_build_dataset_reproducible_for_fixed_seed() -> None:
    dataset_a = build_dataset(num_mazes=5, n=7, wall_prob=0.25, seed=123)
    dataset_b = build_dataset(num_mazes=5, n=7, wall_prob=0.25, seed=123)

    assert dataset_a.model_dump_json() == dataset_b.model_dump_json()


def test_all_labels_and_positions_are_valid() -> None:
    dataset = build_dataset(num_mazes=4, n=8, wall_prob=0.30, seed=9)

    for sample in dataset.samples:
        x, y = sample.pos
        assert 0 <= sample.label <= 3
        assert int(sample.maze[x, y].item()) == 0
        assert isinstance(sample.maze, torch.Tensor)


def test_split_by_maze_has_no_leakage() -> None:
    dataset = build_dataset(num_mazes=12, n=8, wall_prob=0.25, seed=7)
    train_ds, val_ds, test_ds = split_dataset_by_maze(dataset, seed=7)

    train_ids = {s.meta.maze_id for s in train_ds.samples}
    val_ids = {s.meta.maze_id for s in val_ds.samples}
    test_ids = {s.meta.maze_id for s in test_ds.samples}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_class_distribution_matches_sample_count() -> None:
    dataset = build_dataset(num_mazes=8, n=8, wall_prob=0.25, seed=11)
    counts = class_distribution(dataset)

    assert set(counts.keys()) == {0, 1, 2, 3}
    assert sum(counts.values()) == len(dataset.samples)


def test_visualize_writes_sample_file(tmp_path: Path) -> None:
    dataset = build_dataset(num_mazes=1, n=8, wall_prob=0.2, seed=99)
    sample = dataset.samples[0]
    out_file = tmp_path / "sample_vis.txt"

    visualize(sample, out_file)

    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "label=" in content
    assert "meta=" in content


def test_build_dataset_sample_output_writes_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "dataset_sample"
    dataset = build_dataset_sample_output(
        output_dir=out_dir,
        num_mazes=10,
        n=8,
        wall_prob=0.25,
        seed=42,
    )

    assert len(dataset.samples) > 0
    assert (out_dir / "dataset.json").exists()
    assert any(p.name.startswith("sample_") for p in out_dir.iterdir())
