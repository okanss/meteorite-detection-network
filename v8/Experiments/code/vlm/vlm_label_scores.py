#!/usr/bin/env python3
"""VLM answers limited to the 32 types of the Swin models, by likelihood. No training.

Why: the free-text VLM gave a type outside the 32 for 92 of the 777 test images (split 1), which is always wrong, while
Swin and DenseNet can only answer with the 32. This job asks the same question with the same adapter and computes, for
every image, log P(type name + end of answer | image, question) for each of the 32 types. The answer is the most likely
type; a softmax over the 32 gives probabilities.

Fixed on 17 December 2026, before any of these scores existed:
  - the score is the plain sum of the log probabilities of the tokens of the answer, as the model was trained;
    no length normalisation and no correction for the training frequencies, so nothing is chosen on validation or test;
  - validation images are scored only to fit one temperature for the probabilities (calibration);
  - the result is reported whether or not it helps.

The image is encoded once; its features are reused for the 32 candidate answers. --check N compares this, for the first N
images, with the ordinary forward pass (image encoded for every candidate) and stops if they disagree.

    python3 vlm/vlm_label_scores.py --adapter RUNS/V_masked_B0/adapter --split-csv splits/pairing_min50_seed0.csv \
        --eval-split test --images-dir /content/variants/mask_all --out-dir RUNS/V_masked_B0_only32_test \
        --free-answers RUNS/V_masked_B0_test/answers.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from vlm_single_stage import MODEL_NAME, QUESTION, exact_label, label_col  # noqa: E402

END = "<|eot_id|>"


def prompt_text(processor) -> str:
    """The prompt of `vlm_single_stage.py eval`, unchanged."""
    return processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}], add_generation_prompt=True)


def check_template(processor, label: str) -> None:
    """prompt + label + END must be exactly what the model saw in training."""
    full = processor.apply_chat_template([
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]},
        {"role": "assistant", "content": [{"type": "text", "text": label}]}])
    if full.strip() != (prompt_text(processor) + label + END).strip():
        raise SystemExit(f"The chat template doesn't end an answer as expected:\n{full!r}\n{prompt_text(processor) + label + END!r}")


def build_candidates(processor, prompt: str, labels: list[str], prompt_ids: list[int]):
    """Token ids of every candidate answer; makes sure that adding the answer doesn't change the tokens of the prompt."""
    tok = processor.tokenizer
    cands = []
    for l in labels:
        ids = tok(prompt + l + END, add_special_tokens=False)["input_ids"]
        if ids[:len(prompt_ids)] != prompt_ids:
            raise SystemExit(f"the tokens of the prompt change when '{l}' is added")
        cands.append(ids[len(prompt_ids):])
    return cands


def batch_of(inputs, cands, pad_id, torch):
    """Right-padded input for all candidates of one image: ids, attention mask, cross-attention mask."""
    p = inputs["input_ids"][0].tolist(); n = len(cands); m = max(map(len, cands)); L = len(p) + m
    ids = torch.full((n, L), pad_id, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long)
    for i, c in enumerate(cands):
        ids[i, :len(p) + len(c)] = torch.tensor(p + c); att[i, :len(p) + len(c)] = 1
    x = inputs["cross_attention_mask"][0].cpu()                                    # (prompt, images, tiles)
    x = torch.cat([x, x[-1:].repeat(m, 1, 1)], 0)[None].repeat(n, 1, 1, 1)         # new tokens see the image, as in generate()
    return ids, att, x, len(p)


def label_logprobs(model, inputs, cands, pad_id, device, chunk=32, reuse_image=True):
    """log P(candidate | image, prompt) for every candidate."""
    import torch
    mm = model.get_base_model() if hasattr(model, "get_base_model") else model
    core = mm.model
    ids, att, x, n_prompt = batch_of(inputs, cands, pad_id, torch)
    img = {k: inputs[k].to(device) for k in ("pixel_values", "aspect_ratio_ids", "aspect_ratio_mask")}
    states = None
    if reuse_image:
        v = core.vision_model(**img).last_hidden_state
        states = core.multi_modal_projector(v).reshape(-1, v.shape[-2], core.hidden_size)   # as in MllamaModel.forward
    out = []
    for s in range(0, len(cands), chunk):
        j = slice(s, s + chunk); b = ids[j].shape[0]
        extra = ({"cross_attention_states": states.repeat(b, 1, 1)} if reuse_image else {k: t.repeat(b, *[1] * (t.dim() - 1)) for k, t in img.items()})
        logits = mm(input_ids=ids[j].to(device), attention_mask=att[j].to(device), cross_attention_mask=x[j].to(device), use_cache=False, **extra).logits
        for r, c in enumerate(cands[j]):
            lp = logits[r, n_prompt - 1:n_prompt - 1 + len(c)].float().log_softmax(-1)
            out.append(float(lp[torch.arange(len(c)), torch.tensor(c, device=lp.device)].sum()))
    return np.array(out)


def resolve_adapter(adapter):
    """an adapter folder, or (v8) a choice.json written by v8_choose.py: then the adapter chosen on validation"""
    a = str(adapter)
    if a.endswith(".json"):
        a = json.loads(Path(a).read_text())["chosen"]["adapter"]
        print("adapter chosen on validation:", a)
    return a


def load_vlm(adapter):
    adapter = resolve_adapter(adapter)
    from peft import PeftModel
    from unsloth import FastVisionModel
    cfg = Path(adapter) / "adapter_config.json"
    base = json.loads(cfg.read_text()).get("base_model_name_or_path", MODEL_NAME) if cfg.exists() else MODEL_NAME
    print("base model:", base, "| adapter:", adapter)
    model, processor = FastVisionModel.from_pretrained(base, load_in_4bit=True)
    model = PeftModel.from_pretrained(model, adapter)
    FastVisionModel.for_inference(model)
    return model, processor


def main(loader=load_vlm, argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split-csv", required=True, help="its types are the allowed answers")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eval-split", choices=["test", "val"], required=True)
    ap.add_argument("--free-answers", default="", help="answers.csv of the free-text run, for a sanity check")
    ap.add_argument("--chunk", type=int, default=32, help="candidate answers per forward pass")
    ap.add_argument("--check", type=int, default=3, help="compare with the ordinary forward pass on this many images")
    ap.add_argument("--check-tolerance", type=float, default=0.5, help="largest allowed difference in log probability, for answers within 5 of the best (rounding grows for very unlikely answers)")
    ap.add_argument("--min-agreement", type=float, default=0.7, help="smallest allowed agreement with free answers that are among the types (not 1: free text is written token by token, here whole names compete)")
    ap.add_argument("--limit", type=int, default=0, help="for tests only")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    timer = common.Timer()
    split_df = common.load_split(a.split_csv); col = label_col("fine"); labels = sorted(set(split_df[col]))
    df = common.resolve_paths(split_df, a.images_dir, a.allow_missing)
    rows = df[df["split"] == a.eval_split].reset_index(drop=True)
    if a.limit:
        rows = rows.head(a.limit)
    part = out / "label_logprobs.csv"; cols = [f"logp_{i}" for i in range(len(labels))]
    done = pd.read_csv(part, dtype={"image_id": str}) if part.exists() else pd.DataFrame()
    todo = rows[~rows["image_id"].isin(set(done["image_id"]) if len(done) else set())]
    print(f"scoring split: {a.eval_split}; {len(labels)} allowed types; images: {len(rows)}, already scored {len(done)}, to do {len(todo)}")

    worst = 0.0
    if len(todo):
        model, processor = loader(a.adapter)
        device = next(model.parameters()).device
        prompt = prompt_text(processor)
        for l in labels:
            check_template(processor, l)
        pad = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
        cands, new, t0 = None, [], time.time()
        for k, (_, r) in enumerate(todo.iterrows(), 1):
            inputs = processor(Image.open(r["image_path"]).convert("RGB"), prompt, add_special_tokens=False, return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            if cands is None:
                first = ids; cands = build_candidates(processor, prompt, labels, ids)
                print(f"prompt {len(ids)} tokens; answers {min(map(len, cands))}-{max(map(len, cands))} tokens")
            assert ids == first, "the prompt tokens differ between images"
            with torch.inference_mode(), ctx:
                lp = label_logprobs(model, inputs, cands, pad, device, a.chunk)
                if k <= a.check:
                    ref = label_logprobs(model, inputs, cands, pad, device, 4, reuse_image=False)
                    near = ref > ref.max() - 5; diff = float(np.abs(lp - ref)[near].max()); worst = max(worst, diff)
                    print(f"  check {k}: largest difference from the ordinary forward pass {diff:.4f} (all 32 answers: {np.abs(lp - ref).max():.4f}), same answer: {lp.argmax() == ref.argmax()}")
                    if diff > a.check_tolerance:
                        raise SystemExit("CHECK FAILED: reusing the image features changes the scores. Nothing was saved.")
            if not np.isfinite(lp).all():
                raise SystemExit(f"CHECK FAILED: not a finite score for {r['image_id']}")
            new.append({"image_id": r["image_id"], "true_label": r[col], **dict(zip(cols, lp))})
            if k % 50 == 0 or k == len(todo):
                pd.concat([done, pd.DataFrame(new)]).to_csv(part, index=False)
                print(f"  {k}/{len(todo)} answered ({(time.time() - t0) / k:.1f} s per image)")
    timer.mark("scoring")

    d = pd.read_csv(part, dtype={"image_id": str}).set_index("image_id").loc[rows["image_id"]]
    LP = d[cols].to_numpy(float); pred = np.array(labels)[LP.argmax(1)]; true = d["true_label"].tolist()
    mass = np.exp(LP).sum(1)                                   # probability the VLM gives to the 32 types together
    np.savez_compressed(out / f"{a.eval_split}_label_scores.npz", image_id=np.array(d.index, dtype=str), logp=LP, labels=np.array(labels),
                        true=np.array([labels.index(t) for t in true]))
    common.standard_predictions(list(d.index), true_fine_label=true, pred_fine_label=list(pred)).to_csv(out / f"{a.eval_split}_predictions.csv", index=False)
    metrics = {"allowed_types": len(labels), "images": len(d), **common.classification_metrics(true, list(pred), prefix=f"{a.eval_split}_fine_"),
               "mean_probability_of_the_allowed_types": float(mass.mean()), "check_largest_difference": worst}
    if a.free_answers and Path(a.free_answers).exists():
        f = pd.read_csv(a.free_answers, dtype=str, keep_default_na=False).set_index("image_id").answer
        voc = {l.lower(): l for l in labels}; free = pd.Series({i: exact_label(f[i], voc) for i in d.index if i in f.index}); inside = free.isin(labels)
        p = pd.Series(pred, index=d.index).reindex(free.index)
        metrics.update({"free_answers_compared": int(len(free)), "free_answers_outside_the_types": int((~inside).sum()),
                        "same_answer_when_free_answer_is_allowed": float((p[inside] == free[inside]).mean()) if inside.any() else None})
        agree = metrics["same_answer_when_free_answer_is_allowed"]
        print(f"free answers outside the {len(labels)} types: {(~inside).sum()} of {len(free)}; same answer for the others: {agree}")
        if agree is not None and inside.sum() >= 10 and agree < a.min_agreement:
            raise SystemExit(f"CHECK FAILED: only {agree:.2f} of the allowed free answers are reproduced. metrics.json was not written; please report this.")
    common.write_json({"script": "vlm/vlm_label_scores.py", "args": vars(a), "adapter": resolve_adapter(a.adapter), "split_file": Path(a.split_csv).name, "split_sha256": common.file_sha256(a.split_csv),
                       "environment": common.environment_info(), "seconds": timer.marks, "metrics": metrics}, out / "manifest.json")
    common.write_json(metrics, out / "metrics.json")
    print({k: v for k, v in metrics.items() if k.endswith(("accuracy", "macro_f1", "types"))})


if __name__ == "__main__":
    main()
