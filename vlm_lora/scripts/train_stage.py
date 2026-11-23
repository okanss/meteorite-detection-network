#!/usr/bin/env python3
"""Train a single stage using existing Unsloth trainer script.

This wraps your existing trainer entrypoint to keep the new workspace clean.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default="unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    args = ap.parse_args()

    trainer_script = Path(__file__).resolve().parent / "train_unsloth_vision.py"
    if not trainer_script.exists():
        raise FileNotFoundError(f"Expected trainer script at {trainer_script}")

    cmd = [
        "python",
        str(trainer_script),
        "--train-json",
        str(args.train_json),
        "--images-dir",
        str(args.images_dir),
        "--model",
        args.model,
        "--output-dir",
        str(args.output_dir),
        "--max-steps",
        str(args.max_steps),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--learning-rate",
        str(args.learning_rate),
    ]

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
