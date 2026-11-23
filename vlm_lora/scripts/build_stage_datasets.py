#!/usr/bin/env python3
"""Build Stage-1 and Stage-2 message datasets from split manifests.

Stage 1 target: class1name
Stage 2 target: classification
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_message_row(image_path: str, question: str, answer: str) -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": question},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": answer}],
            },
        ]
    }


def convert(split_rows: list[dict], images_dir: Path, stage: str) -> list[dict]:
    out: list[dict] = []
    for r in split_rows:
        image_path = str(images_dir / r["image_file"])
        if stage == "stage1":
            q = "Classify this meteorite thin section into the broad meteorite group. Reply with only the group name."
            a = str(r["class1name"])
        else:
            q = "Classify this meteorite thin section into the meteorite type. Reply with only the type name."
            a = str(r["classification"])
        out.append(make_message_row(image_path, q, a))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        with (args.splits_dir / f"{split}.json").open("r", encoding="utf-8") as f:
            rows = json.load(f)

        s1 = convert(rows, args.images_dir, "stage1")
        s2 = convert(rows, args.images_dir, "stage2")

        with (args.out_dir / f"{split}_stage1.json").open("w", encoding="utf-8") as f:
            json.dump(s1, f, ensure_ascii=False, indent=2)
        with (args.out_dir / f"{split}_stage2.json").open("w", encoding="utf-8") as f:
            json.dump(s2, f, ensure_ascii=False, indent=2)

        print(split, "stage1:", len(s1), "stage2:", len(s2))


if __name__ == "__main__":
    main()
