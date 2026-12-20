#!/usr/bin/env python3
"""T5 of V8_Protocol.md: reinforcement fine-tuning of the VLM with a taxonomic reward.

Reward for an answer to an image of type y: 1 for y, GROUP (0.3) for another of the 32 types of the same broad group, 0 for
any other answer. The objective is the expected reward of the model's answers,
    E[R] = sum_k P(type name k + end of answer | image, question) * R(y, k),
over the 32 type names; any other answer has reward 0, so probability outside the 32 names is also pushed down. It is
computed exactly from the model's probabilities (the same likelihood as vlm_label_scores.py, with gradients), so no answers
are sampled. Its gradient is the policy gradient sum_k P_k R_k grad log P_k.

Training (fixed in the protocol): the training images of the 32 types, one epoch in random order (seed 3407), batches of
8 images, AdamW, learning rate 1e-5, constant, no warm-up. Only the LoRA weights of the starting adapter are trained.
The adapter is saved after 1/3, 2/3 and 3/3 of the epoch (adapter_c1, c2, c3), with the optimizer state, so a cut-off run
continues from the last of them (--resume).

    python3 vlm/vlm_rl.py --adapter RUNS/T5_start/choice.json --split-csv splits/pairing_min50_seed0.csv \
        --images-dir /content/variants/mask_all --out-dir RUNS/T5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from vlm_label_scores import batch_of, build_candidates, check_template, prompt_text, resolve_adapter  # noqa: E402
from vlm_single_stage import MODEL_NAME, label_col  # noqa: E402


def label_logprobs_grad(model, inputs, cands, pad_id, device, torch):
    """log P(candidate | image, prompt) for every candidate, as a tensor with gradients (image encoded once)"""
    mm = model.get_base_model() if hasattr(model, "get_base_model") else model
    core = mm.model
    ids, att, x, n_prompt = batch_of(inputs, cands, pad_id, torch)
    img = {k: inputs[k].to(device) for k in ("pixel_values", "aspect_ratio_ids", "aspect_ratio_mask")}
    v = core.vision_model(**img).last_hidden_state
    states = core.multi_modal_projector(v).reshape(-1, v.shape[-2], core.hidden_size)
    logits = mm(input_ids=ids.to(device), attention_mask=att.to(device), cross_attention_mask=x.to(device), use_cache=False,
                cross_attention_states=states.repeat(len(cands), 1, 1)).logits
    out = []
    for r, c in enumerate(cands):
        lp = logits[r, n_prompt - 1:n_prompt - 1 + len(c)].float().log_softmax(-1)
        out.append(lp[torch.arange(len(c), device=lp.device), torch.tensor(c, device=lp.device)].sum())
    return torch.stack(out)


def reward_matrix(labels, groups, group_reward):
    R = np.array([[1.0 if a == b else (group_reward if groups[a] == groups[b] else 0.0) for b in labels] for a in labels])
    return R


def load_trainable(adapter):
    from peft import PeftModel
    from unsloth import FastVisionModel
    cfg = Path(adapter) / "adapter_config.json"
    base = json.loads(cfg.read_text()).get("base_model_name_or_path", MODEL_NAME) if cfg.exists() else MODEL_NAME
    print("base model:", base, "| starting adapter:", adapter)
    model, processor = FastVisionModel.from_pretrained(base, load_in_4bit=True, use_gradient_checkpointing="unsloth")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    FastVisionModel.for_training(model)
    return model, processor


def main(loader=load_trainable, argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="starting adapter, or the choice.json of v8_choose.py")
    ap.add_argument("--split-csv", required=True); ap.add_argument("--images-dir", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--checkpoints", type=int, default=3)
    ap.add_argument("--group-reward", type=float, default=0.3); ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--limit", type=int, default=0, help="code tests only"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); timer = common.Timer()
    split_df = common.load_split(a.split_csv); col = label_col("fine"); labels = sorted(set(split_df[col]))
    groups = dict(zip(split_df[col], split_df["coarse_label"])); R = reward_matrix(labels, groups, a.group_reward)
    df = common.resolve_paths(split_df, a.images_dir, a.allow_missing); train = df[df["split"] == "train"].reset_index(drop=True)
    order = np.random.default_rng(a.seed).permutation(len(train))
    if a.limit:
        order = order[:a.limit]
    n_steps = math.ceil(len(order) / a.batch); marks = [math.ceil(n_steps * j / a.checkpoints) for j in range(1, a.checkpoints + 1)]
    state_f = out / "state.json"; start_step, start = 0, resolve_adapter(a.adapter)
    if a.resume and state_f.exists():
        st = json.loads(state_f.read_text()); start_step, start = st["step"], st["adapter"]
        print(f"resuming after step {start_step} from {start}")
    if start_step >= n_steps:
        print("training already finished"); return
    model, processor = loader(start)
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(train)} training images, {len(order)} used, {n_steps} steps of {a.batch}; adapters after steps {marks}; "
          f"trainable parameters {sum(p.numel() for p in params):,}")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    if start_step and (Path(start) / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(Path(start) / "optimizer.pt", map_location=device))
    prompt = prompt_text(processor)
    for l in labels:
        check_template(processor, l)
    pad = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else processor.tokenizer.eos_token_id
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    Rt = torch.tensor(R, dtype=torch.float32, device=device); li = {l: i for i, l in enumerate(labels)}
    log_f = out / "rl_log.csv"; log = pd.read_csv(log_f).to_dict("records") if (a.resume and log_f.exists()) else []
    log = [r for r in log if r["step"] <= start_step]            # steps after the last saved adapter are run again
    cands, first, t0 = None, None, time.time()
    model.train()
    for step in range(start_step, n_steps):
        opt.zero_grad(set_to_none=True); stats = []
        rows = train.iloc[order[step * a.batch:(step + 1) * a.batch]]
        for _, r in rows.iterrows():
            inputs = processor(Image.open(r["image_path"]).convert("RGB"), prompt, add_special_tokens=False, return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            if cands is None:
                first = ids; cands = build_candidates(processor, prompt, labels, ids)
            assert ids == first, "the prompt tokens differ between images"
            with ctx:
                lp = label_logprobs_grad(model, inputs, cands, pad, device, torch)
            p = lp.float().exp(); y = li[r[col]]; er = (p * Rt[y]).sum()
            (-er / len(rows)).backward()
            stats.append((float(er), float(p[y]), float(p.sum())))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        s = np.mean(stats, axis=0); log.append({"step": step + 1, "expected_reward": s[0], "p_true": s[1], "p_32_types": s[2], "seconds": time.time() - t0})
        if (step + 1) % 10 == 0 or step + 1 in marks:
            print(f"  step {step + 1}/{n_steps}: expected reward {s[0]:.4f}, P(true type) {s[1]:.4f}, P(any of the 32) {s[2]:.3f}", flush=True)
            pd.DataFrame(log).to_csv(log_f, index=False)
        if step + 1 in marks:
            d = out / f"adapter_c{marks.index(step + 1) + 1}"
            model.save_pretrained(str(d)); processor.save_pretrained(str(d)); torch.save(opt.state_dict(), d / "optimizer.pt")
            state_f.write_text(json.dumps({"step": step + 1, "adapter": str(d)}))
            print(f"saved {d.name} after step {step + 1}", flush=True)
    timer.mark("training")
    common.write_json({"script": "vlm/vlm_rl.py", "args": vars(a), "starting_adapter": resolve_adapter(a.adapter), "images": len(order), "steps": n_steps,
                       "checkpoints": marks, "reward": {"right type": 1.0, "same broad group": a.group_reward, "other": 0.0},
                       "environment": common.environment_info(), "seconds": timer.marks}, out / "rl_done.json")
    print("training finished")


if __name__ == "__main__":
    main()
