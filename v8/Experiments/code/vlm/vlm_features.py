#!/usr/bin/env python3
"""Internal features of the VLM for every image of the 32-type benchmark (one forward pass per image, no training).

For each image and the usual question, the script stores
  vision   the projected image features, averaged over the valid image tiles and patches;
  L<k>     the hidden state after decoder layer k at the last token of the prompt, i.e. where the answer starts.
The features are used by vlm_feature_probe.py. --adapter none uses the original (not fine-tuned) model; its features do not
depend on any split, so they can be tested on all three fall-disjoint splits. A fine-tuned adapter has seen the training
images of one split and can only be tested on that split.

Features are saved in shards of 500 images (features_000.pt, ...); a restart skips finished shards. The .pt files are not
packed into the results zip. features_done.json is written at the end.

    python3 vlm/vlm_features.py --adapter none --split-csv splits/pairing_min50_seed0.csv --images-dir .../mask_all --out-dir RUNS/V_feat_base
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from vlm_label_scores import load_vlm, prompt_text, resolve_adapter  # noqa: E402
from vlm_single_stage import MODEL_NAME  # noqa: E402

SHARD = 500


def load_any(adapter):
    adapter = resolve_adapter(adapter) if adapter != "none" else adapter
    if adapter != "none":
        return load_vlm(adapter)
    from unsloth import FastVisionModel
    print("base model without adapter:", MODEL_NAME)
    model, processor = FastVisionModel.from_pretrained(MODEL_NAME, load_in_4bit=True)
    FastVisionModel.for_inference(model)
    return model, processor


class Extractor:
    def __init__(self, model, layers):
        self.mm = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.core = self.mm.model; self.store = {}
        n = len(self.core.language_model.layers)
        self.layers = sorted({max(0, min(n - 1, round(f * n) - 1)) for f in layers})      # fractions of the depth -> layer indices
        for i in self.layers:
            self.core.language_model.layers[i].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(_m, _a, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            self.store[f"L{i + 1}"] = h[0, -1].detach().float().cpu()
        return f

    def __call__(self, inputs, device):
        img = {k: inputs[k].to(device) for k in ("pixel_values", "aspect_ratio_ids", "aspect_ratio_mask")}
        v = self.core.vision_model(**img).last_hidden_state
        s = self.core.multi_modal_projector(v).reshape(-1, v.shape[-2], self.core.hidden_size)
        ok = img["aspect_ratio_mask"].reshape(-1).bool()
        self.store = {"vision": s[ok].float().mean((0, 1)).cpu()}
        out = self.mm(input_ids=inputs["input_ids"].to(device), attention_mask=inputs["attention_mask"].to(device),
                      cross_attention_mask=inputs["cross_attention_mask"].to(device), cross_attention_states=s, use_cache=False)
        return dict(self.store), int(out.logits[0, -1].argmax())


def main(loader=load_any, argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="adapter folder, or 'none' for the original model")
    ap.add_argument("--split-csv", required=True, help="any split of the benchmark; only its image list is used")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="0.5,0.75,1.0", help="depths of the decoder at which the hidden state is taken")
    ap.add_argument("--free-answers", default="", help="answers.csv of the fine-tuned model: its first answer token must be reproduced")
    ap.add_argument("--limit", type=int, default=0, help="for tests only")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); timer = common.Timer()
    df = common.resolve_paths(common.load_split(a.split_csv), a.images_dir, a.allow_missing)
    df = df[df["split"].isin(["train", "val", "test"])].sort_values("image_id").reset_index(drop=True)
    if a.limit:
        df = df.groupby("split", group_keys=False).head(a.limit).reset_index(drop=True)
    shards = [df.iloc[i:i + SHARD] for i in range(0, len(df), SHARD)]
    todo = [k for k in range(len(shards)) if not (out / f"features_{k:03d}.pt").exists()]
    print(f"{len(df)} images in {len(shards)} shards; {len(todo)} shards to do")
    if todo:
        model, processor = loader(a.adapter); device = next(model.parameters()).device; prompt = prompt_text(processor)
        ex = Extractor(model, [float(x) for x in a.layers.split(",")])
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
        t0, n = time.time(), 0; total = sum(len(shards[k]) for k in todo)
        for k in todo:
            F, first = {}, []
            for r in shards[k].itertuples(index=False):
                inputs = processor(Image.open(r.image_path).convert("RGB"), prompt, add_special_tokens=False, return_tensors="pt")
                with torch.inference_mode(), ctx:
                    f, tok = ex(inputs, device)
                for q, v in f.items():
                    if not torch.isfinite(v).all():
                        raise SystemExit(f"CHECK FAILED: not a finite feature for {r.image_id} ({q})")
                    F.setdefault(q, []).append(v.half())
                first.append(tok); n += 1
                if n % 100 == 0 or n == total:
                    print(f"  {n}/{total} answered ({(time.time() - t0) / n:.2f} s per image)")
            tmp = out / f"tmp_{k:03d}.pt"
            torch.save({"image_id": shards[k].image_id.tolist(), "first_token": first, **{q: torch.stack(v) for q, v in F.items()}}, tmp); tmp.rename(out / f"features_{k:03d}.pt")
        if a.free_answers and Path(a.free_answers).exists():
            ans = pd.read_csv(a.free_answers, dtype=str, keep_default_na=False).set_index("image_id").answer; hit, m = 0, 0
            for k in range(len(shards)):
                d = torch.load(out / f"features_{k:03d}.pt", weights_only=False)
                for i, t in zip(d["image_id"], d["first_token"]):
                    if i in ans.index and ans[i]:
                        m += 1; hit += processor.tokenizer(ans[i], add_special_tokens=False)["input_ids"][0] == t
            print(f"free answers: first token reproduced for {hit} of {m} images")
            if m >= 10 and hit / m < 0.7:
                raise SystemExit("CHECK FAILED: the fine-tuned model is not reproduced. features_done.json was not written; please report this.")
    timer.mark("features")
    d = torch.load(out / "features_000.pt", weights_only=False)
    common.write_json({"script": "vlm/vlm_features.py", "args": vars(a), "images": len(df), "features": {q: list(v.shape[1:]) for q, v in d.items() if hasattr(v, "shape")},
                       "environment": common.environment_info(), "seconds": timer.marks}, out / "features_done.json")
    print("features saved:", [q for q in d if q not in ("image_id", "first_token")])


if __name__ == "__main__":
    main()
