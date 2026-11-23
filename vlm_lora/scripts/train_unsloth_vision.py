#!/usr/bin/env python3
"""Train an Unsloth Vision model on a {image, question, answer} JSON (used here for the ANSMET stage datasets).

This mirrors the successful Unsloth notebook format:
- dataset items are dicts with a single key `messages`
- each message has `role` and `content` blocks of type `image` and `text`

See vlm_lora/README.md for usage.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List


def _taxonomy_instruction(format_style: str) -> str:
    if format_style == "path":
        return "Reply ONLY as Class > Group > Type."
    return 'Reply ONLY as JSON: {"class":"...","group":"...","type":"..."}.'


def build_messages(
    images_dir: Path,
    ex: Dict[str, Any],
    task_mode: str,
    taxonomy_format: str,
) -> Dict[str, Any]:
    image_path = images_dir / ex["image"]
    user_text = str(ex["question"])
    assistant_text = ex["answer"]

    if task_mode == "taxonomy":
        user_text = f"{user_text}\n{_taxonomy_instruction(taxonomy_format)}"

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": user_text},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": assistant_text},
            ],
        },
    ]
    return {"messages": conversation}


def load_clean_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        default="unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--subset", type=int, default=0, help="0 = use all")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument(
        "--task-mode",
        type=str,
        choices=["standard", "taxonomy"],
        default="standard",
        help="standard: classic label/full answer training, taxonomy: enforce taxonomy output format.",
    )
    parser.add_argument(
        "--taxonomy-format",
        type=str,
        choices=["json", "path"],
        default="json",
        help="Used when --task-mode taxonomy.",
    )
    args = parser.parse_args()

    images_dir: Path = args.images_dir
    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    raw = load_clean_json(args.train_json)
    if args.subset and args.subset > 0:
        raw = raw[: args.subset]

    dataset = [
        build_messages(images_dir, ex, args.task_mode, args.taxonomy_format)
        for ex in raw
    ]

    import torch
    from unsloth import FastVisionModel
    from unsloth.chat_templates import get_chat_template
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTTrainer, SFTConfig
    from unsloth import is_bfloat16_supported

    model, tokenizer = FastVisionModel.from_pretrained(
        args.model,
        load_in_4bit=("4bit" in args.model),
        use_gradient_checkpointing="unsloth",
    )

    # Align tokenizer chat template for apply_chat_template usage
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=dataset,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=10,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=25,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=3407,
            output_dir=str(args.output_dir),
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=args.max_seq_len,
            save_strategy="steps",
            save_steps=max(50, args.max_steps // 4),
        ),
    )

    FastVisionModel.for_training(model)
    trainer.train()

    # Save LoRA adapters
    lora_dir = args.output_dir / "lora"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved LoRA adapters to {lora_dir}")


if __name__ == "__main__":
    # Avoid tokenizer parallelism warning spam
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
