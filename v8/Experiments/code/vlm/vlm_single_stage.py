#!/usr/bin/env python3
"""Single-stage VLM (Llama-3.2-11B-Vision + LoRA): training, evaluation with exact labels, and re-scoring.

Training copies Antarctic_Meteorite_Unsloth_Vision_Finetune.ipynb (cells 4-8):
- unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit;
- LoRA r 32, alpha 16, dropout 0, on vision and language layers, attention and MLP;
- batch 2 x 4, AdamW 8-bit, lr 1e-4, weight decay 0.01, 10 warm-up steps, cosine schedule;
- max_length 2048, seed 3407;
- the same prompt and label-only answers.

What changes:
- **One uninterrupted schedule.** max_steps = ceil(train / 8) x epochs. Checkpoints are kept, so a
  disconnected Colab session resumes the same schedule (--resume) instead of starting a new one.
- **Training is recorded.** trainer_state.json, the loss log, the run time, GPU and package versions are
  all saved next to the adapter.
- **Exact-label evaluation.** The model's raw answers are saved (answers.csv), so re-scoring never needs
  a GPU again. Scoring uses exact labels:
  - an answer counts as correct only if its first line equals the true type (ignoring case, extra spaces
    and a trailing full stop);
  - the old _extract_label score (cut at the first full stop) is reported next to it, for comparison.

Splits:
  --split-csv splits/swin_all.csv   (default)
      The 7,555 de-duplicated images in the nested Swin-family split. It trains on 'train' (5,289 images)
      and tests on 'test' (1,133 images). The 885 images of the reported Swin test set are part of that
      test set, so the results include a row directly comparable with the Swin model.
  --split-csv splits/vlm_8020.csv
      The original protocol: 6,048 / 1,512, seed 3407.

Subcommands:
  train    fine-tune and save the adapter (GPU, about 4-5 h for 10 epochs on 5,289 images)
  eval     answer every test image with an adapter and score it (GPU). Works with an existing adapter
           too, e.g. the original coarse-only adapter on Drive, to settle how 89.4 % was scored.
  rescore  re-score an answers.csv (CPU only)

Examples:
  python3 vlm/vlm_single_stage.py train --level fine --epochs 10 --images-dir /content/images --out-dir $RUNS/vlm_fine
  python3 vlm/vlm_single_stage.py eval  --level fine --adapter $RUNS/vlm_fine/adapter --images-dir /content/images --out-dir $RUNS/vlm_fine
  python3 vlm/vlm_single_stage.py eval  --level coarse --split-csv splits/vlm_8020.csv \
          --adapter /content/drive/MyDrive/Antarctic_Meteorites/Models/ant_lora_XXXX --images-dir /content/images --out-dir $RUNS/vlm_coarse_original
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

MODEL_NAME = "unsloth/Llama-3.2-11B-Vision-Instruct-bnb-4bit"
QUESTION = "What type of meteorite is shown in this thin section image? Reply with only the meteorite type name."


# --------------------------------------------------------------------------- labels (CPU)
def legacy_extract_label(text) -> str:
    """The original _extract_label (cuts at the first full stop). Kept only for comparison."""
    if text is None:
        return ""
    t = str(text).strip()
    if not t:
        return ""
    t = t.splitlines()[0].strip()
    t = t.split(".", 1)[0].strip()
    return re.sub(r"[^A-Za-z0-9 _\-]+", "", t).strip()


def normalize_answer(text) -> str:
    """First line, collapsed spaces, no surrounding quotes, no trailing full stop. Internal full stops stay."""
    if text is None:
        return ""
    t = str(text).strip()
    if not t:
        return ""
    t = t.splitlines()[0].strip().strip("\"'`").strip()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(".").strip()


def exact_label(answer, vocab: dict[str, str]) -> str:
    """Map an answer to a known type (case-insensitive exact match); otherwise keep the answer (counts as wrong)."""
    a = normalize_answer(answer)
    return vocab.get(a.lower(), a if a else "<EMPTY>")


def label_col(level: str) -> str:
    return "coarse_label" if level == "coarse" else "fine_label"


def score(answers: pd.DataFrame, level: str, vocab_labels, out: Path, split_df: pd.DataFrame | None = None,
          split_name: str = "test") -> dict:
    vocab = {l.lower(): l for l in vocab_labels}
    answers = answers.copy()
    answers["pred_exact"] = [exact_label(a, vocab) for a in answers["answer"]]
    answers["in_vocabulary"] = answers["pred_exact"].isin(set(vocab.values()))
    answers["true_legacy"] = [legacy_extract_label(t) for t in answers["true_label"]]
    answers["pred_legacy"] = [legacy_extract_label(a) or "<EMPTY>" for a in answers["answer"]]
    answers.to_csv(out / "answers_scored.csv", index=False)

    result = {
        "level": level,
        **common.classification_metrics(answers["true_label"], answers["pred_exact"], prefix="exact_"),
        **common.classification_metrics(answers["true_legacy"], answers["pred_legacy"], prefix="legacy_truncated_"),
        "answers_not_a_known_type": int((~answers["in_vocabulary"]).sum()),
        "distinct_true_labels_exact": int(answers["true_label"].nunique()),
        "distinct_true_labels_legacy": int(answers["true_legacy"].nunique()),
    }
    common.per_class_table(answers["true_label"], answers["pred_exact"]).to_csv(out / "per_class_exact.csv", index=False)
    t, p = f"true_{level}_label", f"pred_{level}_label"
    common.standard_predictions(answers["image_id"], **{t: answers["true_label"], p: answers["pred_exact"]}).to_csv(
        out / "test_predictions.csv", index=False)

    if split_df is not None and "subset" in split_df.columns:
        sub_ids = set(split_df.loc[(split_df["split"] == split_name) & (split_df["subset"] == "min50"), "image_id"])
        sub = answers[answers["image_id"].isin(sub_ids)]
        if len(sub):
            result["swin_test_subset"] = {
                "note": f"the {split_name} images of the reported Swin split (32 types, 5 groups)",
                **common.classification_metrics(sub["true_label"], sub["pred_exact"], prefix="exact_")}
    common.write_json(result, out / "metrics.json")
    return result


# --------------------------------------------------------------------------- data
def load_rows(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_df = common.load_split(args.split_csv)
    df = common.resolve_paths(split_df, args.images_dir, args.allow_missing)
    if args.limit_per_split:
        df = df.groupby("split", group_keys=False).head(args.limit_per_split).reset_index(drop=True)
    return df, split_df


def to_messages(path: str, answer: str, question: str = QUESTION) -> dict:
    return {"messages": [
        {"role": "user", "content": [{"type": "image", "image": path}, {"type": "text", "text": question}]},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]}


# --------------------------------------------------------------------------- v8 training data (V8_Protocol.md, T3 and T4)
PAIR_QUESTION = "Is the meteorite in this thin section image {a} or {b}? Reply with only the meteorite type name."
DESCRIPTION_QUESTION = "Which meteorite type is shown in this thin section image, and what are its typical features?"


def balanced_weights(train: pd.DataFrame):
    """every type equally likely, every fall within a type equally likely, every image of a fall equally likely
    (balanced_item_weights of swin/run_swin.py with type and fall powers 0)"""
    import numpy as np
    n_types = train["fine_label"].nunique()
    falls = train.groupby("fine_label")["group_id"].transform("nunique")
    n_tg = train.groupby(["fine_label", "group_id"])["image_id"].transform("size")
    w = (1.0 / (n_types * falls * n_tg)).to_numpy(np.float64)
    return w / w.sum()


def extra_questions(path, allow_unapproved=False):
    """type -> (question builder, answer builder). Look-alike pairs (columns type, partner) or type descriptions
    (columns type, description_draft, approved_by_OU, OU_corrected_description; only approved rows are used)."""
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "partner" in t.columns:
        return "pairs", dict(zip(t["type"], t["partner"]))
    status = t["approved_by_OU"].str.strip().str.lower()
    if not allow_unapproved and not status.isin(["yes", "no"]).all():
        raise SystemExit(f"{path}: {int((~status.isin(['yes', 'no'])).sum())} descriptions are not yet approved or rejected by O.U.")
    text = t["OU_corrected_description"].where(t["OU_corrected_description"].str.strip() != "", t["description_draft"])
    keep = status.eq("yes") | allow_unapproved
    return "descriptions", dict(zip(t["type"][keep], text[keep]))


def v8_data(train: pd.DataFrame, args, col: str):
    """the training examples of all epochs: per epoch, len(train) balanced draws (or every image once), each followed by
    its extra question if one is defined; fixed by seed 3407, so a resumed run sees the same list"""
    import numpy as np
    rng = np.random.default_rng(3407)
    kind, extra = extra_questions(args.extra_questions, args.allow_unapproved) if args.extra_questions else (None, {})
    w = balanced_weights(train) if args.balance == "full" else None
    data, n_extra, drawn = [], 0, []
    for _ in range(args.epochs):
        idx = rng.choice(len(train), size=len(train), replace=True, p=w) if w is not None else rng.permutation(len(train))
        for i in idx:
            r = train.iloc[i]; data.append(to_messages(r["image_path"], r[col])); drawn.append(r[col])
            if r[col] in extra:
                if kind == "pairs":
                    a, b = (r[col], extra[r[col]]) if rng.random() < 0.5 else (extra[r[col]], r[col])
                    data.append(to_messages(r["image_path"], r[col], PAIR_QUESTION.format(a=a, b=b)))
                else:
                    data.append(to_messages(r["image_path"], f"{r[col]}: {extra[r[col]]}", DESCRIPTION_QUESTION))
                n_extra += 1
    counts = pd.Series(drawn).value_counts()
    info = {"balance": args.balance, "extra_questions": kind, "extra_file": Path(args.extra_questions).name if args.extra_questions else "",
            "draws": len(drawn), "extra_examples": n_extra, "types_drawn": int(counts.size),
            "draws_per_type_min_max": [int(counts.min()), int(counts.max())]}
    return data, info


class SaveEpochAdapters:
    """saves the adapter after every epoch to OUT/adapter_e1, adapter_e2, ... (made a TrainerCallback in cmd_train)"""

    def __init__(self, every, out, model, tokenizer):
        self.every, self.out, self.model, self.tok = every, Path(out), model, tokenizer

    def on_step_end(self, args, state, control, **kw):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            d = self.out / f"adapter_e{math.ceil(state.global_step / self.every)}"
            if not (d / "adapter_config.json").exists():
                self.model.save_pretrained(str(d)); self.tok.save_pretrained(str(d)); print(f"saved epoch adapter {d.name} at step {state.global_step}", flush=True)
        return control


# --------------------------------------------------------------------------- train (GPU)
def cmd_train(args) -> None:
    import torch
    from unsloth import FastVisionModel, is_bfloat16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    common.set_seed(3407)
    timer = common.Timer()
    df, _ = load_rows(args)
    col = label_col(args.level)
    train_splits = args.train_on.split(",")
    train = df[df["split"].isin(train_splits)].reset_index(drop=True)
    v8 = args.balance != "none" or bool(args.extra_questions)
    if v8:
        data, v8info = v8_data(train, args, col)
        max_steps = math.ceil(len(data) / (args.batch_size * args.grad_accum)); steps_per_epoch = math.ceil(max_steps / args.epochs)
        print(f"train on {train_splits}: {len(train)} images, {len(data)} examples in {args.epochs} epochs ({v8info}), {steps_per_epoch} steps per epoch, {max_steps} steps")
    else:
        data = [to_messages(p, a) for p, a in zip(train["image_path"], train[col])]; v8info = None
        steps_per_epoch = math.ceil(len(data) / (args.batch_size * args.grad_accum))
        max_steps = steps_per_epoch * args.epochs
        print(f"train on {train_splits}: {len(data)} images, {steps_per_epoch} steps per epoch, {max_steps} steps")

    model, tokenizer = FastVisionModel.from_pretrained(MODEL_NAME, load_in_4bit=True, use_gradient_checkpointing="unsloth")
    model = FastVisionModel.get_peft_model(
        model, finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, r=args.lora_r, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407)
    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, data_collator=UnslothVisionDataCollator(model, tokenizer), train_dataset=data,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
            warmup_steps=10, max_steps=max_steps, learning_rate=1e-4,
            fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(), logging_steps=25,
            optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="cosine", seed=3407,
            output_dir=str(out / "trainer"), report_to="none", remove_unused_columns=False,
            dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=2048,
            save_strategy="steps", save_steps=steps_per_epoch, save_total_limit=2,
        ),
    )
    if v8:
        from transformers import TrainerCallback
        trainer.add_callback(type("SaveEpochAdaptersCB", (SaveEpochAdapters, TrainerCallback), {})(steps_per_epoch, out, model, tokenizer))
    stats = trainer.train(resume_from_checkpoint=True if args.resume else None)
    timer.mark("training")
    model.save_pretrained(str(out / "adapter")); tokenizer.save_pretrained(str(out / "adapter"))
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    pd.DataFrame(trainer.state.log_history).to_csv(out / "training_log.csv", index=False)
    common.write_json({
        "script": "vlm/vlm_single_stage.py train", "args": vars(args), "split_file": Path(args.split_csv).name,
        "split_sha256": common.file_sha256(args.split_csv), "train_images": len(data),
        "steps_per_epoch": steps_per_epoch, "max_steps": max_steps, "epochs": args.epochs,
        "global_step": trainer.state.global_step, "epoch_reached": trainer.state.epoch,
        "train_runtime_s": stats.metrics.get("train_runtime"), "lora": {"r": args.lora_r, "alpha": 16, "dropout": 0}, "v8": v8info,
        "environment": common.environment_info(), "seconds": timer.marks,
    }, out / "train_manifest.json")
    print("saved adapter to", out / "adapter")


# --------------------------------------------------------------------------- eval (GPU)
def cmd_eval(args) -> None:
    import torch
    from PIL import Image
    from peft import PeftModel
    from unsloth import FastVisionModel

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    timer = common.Timer()
    df, split_df = load_rows(args)
    col = label_col(args.level)
    test = df[df["split"] == args.eval_split].reset_index(drop=True)
    print(f"scoring split: {args.eval_split}")
    vocab_labels = sorted(set(split_df[col]))

    answers_path = out / "answers.csv"
    done = pd.read_csv(answers_path, dtype=str, keep_default_na=False) if answers_path.exists() else pd.DataFrame()
    done_ids = set(done["image_id"]) if len(done) else set()
    todo = test[~test["image_id"].isin(done_ids)]
    print(f"test images: {len(test)}; already answered: {len(done_ids)}; to do: {len(todo)}")

    import json
    cfg_path = Path(args.adapter) / "adapter_config.json"
    base = json.loads(cfg_path.read_text()).get("base_model_name_or_path", MODEL_NAME) if cfg_path.exists() else MODEL_NAME
    print("base model:", base, "| adapter:", args.adapter)
    model, tokenizer = FastVisionModel.from_pretrained(base, load_in_4bit=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    FastVisionModel.for_inference(model)
    torch.manual_seed(3407)
    gen = dict(max_new_tokens=32, use_cache=not args.no_cache)
    if args.decoding == "sample":      # as in the original notebooks
        gen.update(temperature=0.05, min_p=0.1, do_sample=True)
    else:
        gen.update(do_sample=False)

    t_start, new_rows = time.time(), []
    for k, (_, r) in enumerate(todo.iterrows(), 1):
        img = Image.open(r["image_path"]).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]
        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(img, input_text, add_special_tokens=False, return_tensors="pt").to("cuda")
        n_in = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            o = model.generate(**inputs, **gen)
        new_rows.append({"image_id": r["image_id"], "true_label": r[col],
                         "answer": tokenizer.decode(o[0][n_in:], skip_special_tokens=True)})
        if k % 50 == 0 or k == len(todo):
            pd.concat([done, pd.DataFrame(new_rows)]).to_csv(answers_path, index=False)
            print(f"  {k}/{len(todo)} answered ({(time.time() - t_start) / k:.1f} s per image)")
    timer.mark("inference")
    answers = pd.read_csv(answers_path, dtype=str, keep_default_na=False)
    result = score(answers, args.level, vocab_labels, out, split_df, args.eval_split)
    common.write_json({
        "script": "vlm/vlm_single_stage.py eval", "args": vars(args), "adapter": args.adapter,
        "split_file": Path(args.split_csv).name, "split_sha256": common.file_sha256(args.split_csv),
        "test_images": len(test), "decoding": gen, "environment": common.environment_info(),
        "seconds": timer.marks, "metrics": result,
    }, out / "manifest.json")
    print({k: v for k, v in result.items() if k.endswith(("accuracy", "macro_f1_true_labels", "weighted_f1"))})


def cmd_rescore(args) -> None:
    out = Path(args.out_dir)
    split_df = common.load_split(args.split_csv)
    answers = pd.read_csv(out / "answers.csv", dtype=str, keep_default_na=False)
    result = score(answers, args.level, sorted(set(split_df[label_col(args.level)])), out, split_df)
    print({k: v for k, v in result.items() if not isinstance(v, dict)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval", "rescore"):
        p = sub.add_parser(name)
        p.add_argument("--level", choices=["fine", "coarse"], default="fine")
        p.add_argument("--split-csv", default=str(common.SPLITS_DIR / "swin_all.csv"))
        p.add_argument("--out-dir", required=True)
        if name != "rescore":
            p.add_argument("--images-dir", required=True)
            p.add_argument("--allow-missing", action="store_true")
            p.add_argument("--limit-per-split", type=int, default=0, help="for code tests only")
    t = sub.choices["train"]
    t.add_argument("--epochs", type=int, default=None, help="default 10 for fine, 3 for coarse (as in v4)")
    t.add_argument("--train-on", default="train", help="comma-separated splits to train on")
    t.add_argument("--lora-r", type=int, default=32)
    t.add_argument("--batch-size", type=int, default=2)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--resume", action="store_true", help="continue from the last checkpoint in OUT_DIR/trainer")
    t.add_argument("--balance", choices=["none", "full"], default="none", help="v8 T3: per epoch, len(train) draws with every type and every fall within a type equally likely")
    t.add_argument("--extra-questions", default="", help="v8 T4: look-alike pairs CSV or type descriptions CSV")
    t.add_argument("--allow-unapproved", action="store_true", help="code tests only: use type descriptions that O.U. has not approved")
    e = sub.choices["eval"]
    e.add_argument("--adapter", required=True)
    e.add_argument("--decoding", choices=["sample", "greedy"], default="sample",
                   help="sample = temperature 0.05, min-p 0.1 (original single-stage); greedy = two-stage setting")
    e.add_argument("--no-cache", action="store_true", help="use_cache=False as in the original notebook (much slower)")
    e.add_argument("--eval-split", choices=["test", "val"], default="test",
                   help="split to answer (val: for choosing a model combination without touching the test images)")
    args = ap.parse_args()
    if args.cmd == "train" and args.epochs is None:
        args.epochs = 10 if args.level == "fine" else 3
    {"train": cmd_train, "eval": cmd_eval, "rescore": cmd_rescore}[args.cmd](args)


if __name__ == "__main__":
    main()
