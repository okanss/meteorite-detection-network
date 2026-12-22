#!/usr/bin/env python3
"""Standardized timing (V9_Protocol.md, B8): the whole-image Swin model and the v8 combination (internal representation of the
fine-tuned VLM -> linear probe -> averaged with Swin), on one GPU, the same test images, batch 1, 5 warm-up images, synchronized timing.
End to end per image: open the file, preprocess, forward, combine. The probe is a linear layer of the size of the chosen v8 probe
(last decoder layer, 32 types); its weights do not affect the time. Swin uses bfloat16 autocast (as trained); the VLM is the 4-bit
Unsloth model with its LoRA adapter (as trained). Also: Swin throughput at batch 32 (resize + forward), parameters, peak memory.

    python3 v9/v9_timing.py --swin-checkpoint runs/B1_swin_s1_seed42/best_model.pth --adapter <v7 runs>/V_masked_B0/adapter \
        --split-csv splits/pairing_min50_seed0.csv --images-dir <mask444> --out runs/B8_timing --n 200
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

CODE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "vlm"))
import common  # noqa: E402
_s = importlib.util.spec_from_file_location("rs", CODE / "swin/run_swin.py"); rs = importlib.util.module_from_spec(_s); _s.loader.exec_module(rs)


def stats(ms):
    t = sorted(ms); return {"timed_images": len(ms), "ms_mean": round(statistics.fmean(ms), 1), "ms_median": round(statistics.median(ms), 1), "ms_p95": round(t[int(0.95 * (len(t) - 1))], 1),
                            "images_per_second": round(1000 / statistics.fmean(ms), 3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--swin-checkpoint", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--split-csv", required=True)
    ap.add_argument("--images-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=200); ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--skip-vlm", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda"); rs.AMP = True; sync = torch.cuda.synchronize
    df = common.resolve_paths(common.load_split(a.split_csv), a.images_dir); df = df[df.split == "test"].sort_values("image_id").head(a.n + a.warmup).reset_index(drop=True)
    ck = torch.load(a.swin_checkpoint, map_location="cpu", weights_only=False); sw = rs.DualHeadSwin(len(ck["coarse2idx"]), len(ck["fine2idx"]), pretrained=False); sw.load_state_dict(ck["model_state"]); sw.to(dev).eval()
    tf = rs.T.Compose([rs.T.ToTensor(), rs.T.Normalize(rs.MEAN, rs.STD)]); res = {"gpu": torch.cuda.get_device_name(0), "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
                                                                               "torch": torch.__version__, "images": a.n, "warmup": a.warmup, "batch": 1}

    def swin_probs(path):
        with Image.open(path) as im:
            x = tf(im.convert("RGB").resize((rs.PATCH_SIZE, rs.PATCH_SIZE), Image.BILINEAR)).unsqueeze(0).to(dev)
        with rs._autocast(dev):
            c, f = sw(x)
        return torch.softmax(f.float(), 1)

    torch.cuda.reset_peak_memory_stats(); ms = []
    with torch.no_grad():
        for k, p in enumerate(df.image_path):
            sync(); t0 = time.perf_counter(); _ = swin_probs(p).argmax().item(); sync()
            if k >= a.warmup: ms.append((time.perf_counter() - t0) * 1000)
    res["swin"] = {**stats(ms), "parameters_total": sum(p.numel() for p in sw.parameters()), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "precision": "bfloat16 autocast"}
    with torch.no_grad():                               # throughput at batch 32 (decode + resize + forward)
        paths = list(df.image_path)[:160]; sync(); t0 = time.perf_counter()
        for i in range(0, len(paths), 32):
            xs = []
            for p in paths[i:i + 32]:
                with Image.open(p) as im:
                    xs.append(tf(im.convert("RGB").resize((rs.PATCH_SIZE, rs.PATCH_SIZE), Image.BILINEAR)))
            with rs._autocast(dev):
                _ = sw(torch.stack(xs).to(dev))
        sync(); res["swin"]["images_per_second_batch32"] = round(len(paths) / (time.perf_counter() - t0), 2)
    if not a.skip_vlm:
        import vlm_features as vf
        model, processor = vf.load_any(a.adapter); prompt = vf.prompt_text(processor); ex = vf.Extractor(model, [1.0]); vdev = next(model.parameters()).device
        hidden = model.get_base_model().model.hidden_size if hasattr(model, "get_base_model") else model.model.hidden_size
        probe = torch.nn.Linear(hidden, len(ck["fine2idx"])).to(vdev); torch.cuda.reset_peak_memory_stats(); ms_h, ms_v = [], []
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            for k, p in enumerate(df.image_path):
                sync(); t0 = time.perf_counter()
                inputs = processor(Image.open(p).convert("RGB"), prompt, add_special_tokens=False, return_tensors="pt")
                with ctx:
                    f, _ = ex(inputs, vdev)
                h = [v for q, v in f.items() if q != "vision"][-1].to(vdev).float(); pv = torch.softmax(probe(h.unsqueeze(0)), 1); sync(); t1 = time.perf_counter()
                ps = swin_probs(p); _ = (0.8 * pv.to(dev) + 0.2 * ps).argmax().item(); sync()
                if k >= a.warmup: ms_v.append((t1 - t0) * 1000); ms_h.append((time.perf_counter() - t0) * 1000)
        res["vlm_features_only"] = stats(ms_v); res["vlm_features_plus_swin"] = {**stats(ms_h), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                                                                  "parameters_total_vlm": int(sum(p.numel() for p in model.parameters())), "precision": "VLM 4-bit with bfloat16 compute; Swin bfloat16 autocast",
                                                                                  "note": "probe = linear layer of the probe's size; Swin weight in the average as split 1 (0.2)"}
    (out / "timing.json").write_text(json.dumps({**res, "environment": common.environment_info()}, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
