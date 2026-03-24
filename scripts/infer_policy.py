from __future__ import annotations

import argparse
from pathlib import Path

from ml_maze.inference import (
    load_grid,
    render_trajectory,
    run_inference_from_checkpoint,
    save_inference_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer maze trajectory with trained policy."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("output/checkpoints/best_policy.pt"),
    )
    parser.add_argument("--grid-file", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("output/inference"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    grid = load_grid(args.grid_file)
    result = run_inference_from_checkpoint(
        checkpoint_path=args.checkpoint,
        grid=grid,
        max_steps=args.max_steps,
        device=args.device,
    )

    txt_path = args.output_dir / "trajectory.txt"
    json_path = args.output_dir / "trajectory.json"

    render_trajectory(
        grid=grid,
        result=result,
        output_path=txt_path,
        checkpoint_path=args.checkpoint,
    )
    save_inference_json(result, json_path)

    print(
        "inference done | "
        f"status={result.status} | "
        f"steps={result.num_steps} | "
        f"trajectory={result.trajectory} | "
        f"text={txt_path} | json={json_path}"
    )


if __name__ == "__main__":
    main()
