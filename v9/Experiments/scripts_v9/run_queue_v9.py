#!/usr/bin/env python3
"""v9 GPU queue (V9_Protocol.md). Reuses the resumable queue of v7 (run_queue.py: finished jobs are skipped, a training run continues
from its last epoch, the status of every job is appended to jobs_status.csv, logs per job).

    python3 run_queue_v9.py --phases v9smoke ...   # every code path on a few images (~20 min)
    python3 run_queue_v9.py --phases v9a ...       # B1 principal benchmark (18 runs) + B2 matched preprocessing (11 runs), ~5 h
    python3 run_queue_v9.py --phases v9b ...       # B3 controlled exposure (9), B4 5-fold CV (10), B6 sample diversity (6), ~3 h
    python3 run_queue_v9.py --phases v9c ...       # B5 learning curves (20 runs), ~2 h
    python3 run_queue_v9.py --phases v9d ...       # B7 DINOv2, B8 timing, B9 meteorites classified after March 2026, ~1 h

Paths: --v9 the unpacked v9 bundle (code/, scripts/, splits/, masks_v9/, new_records/, V9_Protocol.md), --runs the output folder,
--v7runs the v7 runs folder on Drive (read only; only the v7 VLM adapter, for the timing of the v8 combination), --images the original
images, --variants where the image versions are built (orig444, mask444, new444).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_queue import Q, utc  # noqa: E402

SWIN = ["--input", "resize", "--epochs", "20", "--batch-size", "32", "--lr", "1e-4", "--weight-decay", "0.01", "--alpha", "0.3", "--amp", "--cache-images", "--resume"]
BAL = ["--balance-type", "0", "--balance-fall", "0"]
CFG = {"swin": [], "bal": BAL}
NEED = {"orig444": 7555, "mask444": 7555, "new444": 33}


class Q9(Q):
    def __init__(self, a):
        a.v7 = a.v9; a.swin_epochs = 20; super().__init__(a); self.v9 = Path(a.v9); self.v7runs = Path(a.v7runs)

    def img(self, variant):
        return {"orig": self.a.images, "new444": str(Path(self.a.variants) / "new_records" / "mask444")}.get(variant, str(Path(self.a.variants) / variant))

    def variant_ready(self, v):
        if v in ("orig", "none"):
            return True
        d = Path(self.img(v)); return d.is_dir() and sum(1 for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) >= NEED[v]

    def build_variant(self, v):
        log = self.runs / "logs" / f"variant_{v}.log"; print(f"{utc()}  building image version '{v}' (a few minutes)", flush=True)
        if v == "new444":
            args = ["--images-dir", str(self.v9 / "new_records"), "--masks-dir", str(self.v9 / "masks_v9" / "masks_new_records"), "--out-root", str(Path(self.a.variants) / "new_records"), "--variants", "mask444"]
        else:
            args = ["--images-dir", self.a.images, "--masks-dir", str(self.v9 / "masks_v9" / "masks"), "--out-root", self.a.variants, "--variants", v]
        cmd = [self.a.sys_py, "-I", str(self.v9 / "code" / "v9" / "v9_variants.py"), *args, "--workers", str(os.cpu_count() or 4)]
        with open(log, "a") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not self.variant_ready(v):
            raise RuntimeError(f"building image version {v} failed: see {log}")

    def sw(self, phase, name, split, variant, seed, *extra):
        cmd = [self.a.py, "-u", "swin/run_swin.py", "--split-csv", str(self.spl / split), "--images-dir", self.img(variant), "--out-dir", str(self.runs / name),
               *SWIN, "--seed", str(seed), "--num-workers", str(self.a.workers), *extra]
        self.add(phase, name, variant, cmd, "metrics.json")

    def build(self):
        R = self.runs; F = [f"pairing_min50_seed{s}.csv" for s in range(3)]; M = [f"meteorite_min50_seed{s}.csv" for s in range(3)]
        # ---------------- smoke: every new code path on a few images
        self.sw("v9smoke", "smoke9_swin", F[0], "mask444", 42, "--limit-per-split", "8")
        self.jobs[-1]["cmd"][self.jobs[-1]["cmd"].index("--epochs") + 1] = "1"
        self.add("v9smoke", "smoke9_score_new", "new444", [self.a.py, "-u", "v9/v9_score_images.py", "--checkpoint", str(R / "smoke9_swin" / "best_model.pth"), "--images-dir", self.img("new444"),
                                                            "--out", str(R / "smoke9_score_new" / "scores.npz")], "score_done.json", needs=[str(R / "smoke9_swin" / "best_model.pth")])
        self.add("v9smoke", "smoke9_dino_features", "mask444", [self.a.py, "-u", "dino/dino_probe.py", "extract", "--split-csv", str(self.spl / F[0]), "--images-dir", self.img("mask444"),
                                                                 "--out", str(R / "smoke9_dino_features"), "--limit", "400"], "extract_done.json")
        self.add("v9smoke", "smoke9_dino_heads", "mask444", [self.a.py, "-u", "dino/dino_probe.py", "heads", "--features", str(R / "smoke9_dino_features" / "features.npz"), "--split-csv", str(self.spl / F[0]),
                                                              "--out", str(R / "smoke9_dino_heads")], "metrics.json", needs=[str(R / "smoke9_dino_features" / "extract_done.json")])
        self.add("v9smoke", "smoke9_timing", "mask444", [self.a.py, "-u", "v9/v9_timing.py", "--swin-checkpoint", str(R / "smoke9_swin" / "best_model.pth"), "--adapter", str(self.v7runs / "V_masked_B0" / "adapter"),
                                                          "--split-csv", str(self.spl / F[0]), "--images-dir", self.img("mask444"), "--out", str(R / "smoke9_timing"), "--n", "3", "--warmup", "1"], "timing.json",
                 needs=[str(R / "smoke9_swin" / "best_model.pth")])
        # ---------------- v9a: B1 principal benchmark, then B2 matched preprocessing (the fall-disjoint mask444 runs are B1's seed 42)
        for s in range(3):
            for cfg in ("swin", "bal"):
                for seed in (42, 43, 44):
                    self.sw("v9a", f"B1_{cfg}_s{s+1}_seed{seed}", F[s], "mask444", seed, *CFG[cfg])
        for var in ("orig444", "mask444"):
            self.sw("v9a", f"B2_imagelevel_{var}", "swin_min50.csv", var, 42)
            for s in range(3):
                self.sw("v9a", f"B2_metdisj_s{s+1}_{var}", M[s], var, 42)
        for s in range(3):
            self.sw("v9a", f"B2_falldisj_s{s+1}_orig444", F[s], "orig444", 42)
        # ---------------- v9b: B3 controlled exposure, B4 grouped 5-fold cross-validation, B6 sample diversity
        for c in (1, 2, 3):
            for seed in (42, 43, 44):
                self.sw("v9b", f"B3_C{c}_seed{seed}", f"exposure_C{c}.csv", "mask444", seed)
        for k in range(5):
            for cfg in ("swin", "bal"):
                self.sw("v9b", f"B4_cv5_fold{k}_{cfg}", f"cv5_fold{k}.csv", "mask444", 42, *CFG[cfg])
        for d in range(3):
            for arm in ("A_fewer_falls", "B_more_falls"):
                self.sw("v9b", f"B6_div_{arm}_d{d}", f"div_{arm}_d{d}.csv", "mask444", 42)
        # ---------------- v9c: B5 learning curves (100% = B1 seed 42)
        for p in sorted(self.spl.glob("lc_s*_d*_f*.csv")):
            self.sw("v9c", f"B5_{p.stem}", p.name, "mask444", 42)
        # ---------------- v9d: B7 DINOv2, B8 timing, B9 meteorites classified after March 2026
        self.add("v9d", "B7_dino_features", "mask444", [self.a.py, "-u", "dino/dino_probe.py", "extract", "--split-csv", ",".join(str(self.spl / f) for f in F), "--images-dir", self.img("mask444"),
                                                         "--out", str(R / "B7_dino_features")], "extract_done.json")
        for s in range(3):
            self.add("v9d", f"B7_dino_s{s+1}", "mask444", [self.a.py, "-u", "dino/dino_probe.py", "heads", "--features", str(R / "B7_dino_features" / "features.npz"), "--split-csv", str(self.spl / F[s]),
                                                           "--out", str(R / f"B7_dino_s{s+1}")], "metrics.json", needs=[str(R / "B7_dino_features" / "extract_done.json")])
        ck = R / "B1_swin_s1_seed42" / "best_model.pth"
        self.add("v9d", "B8_timing", "mask444", [self.a.py, "-u", "v9/v9_timing.py", "--swin-checkpoint", str(ck), "--adapter", str(self.v7runs / "V_masked_B0" / "adapter"), "--split-csv", str(self.spl / F[0]),
                                                 "--images-dir", self.img("mask444"), "--out", str(R / "B8_timing"), "--n", "200"], "timing.json", needs=[str(ck)])
        for s in range(3):
            for cfg in ("swin", "bal"):
                c = R / f"B1_{cfg}_s{s+1}_seed42" / "best_model.pth"
                self.add("v9d", f"B9_{cfg}_s{s+1}", "new444", [self.a.py, "-u", "v9/v9_score_images.py", "--checkpoint", str(c), "--images-dir", self.img("new444"), "--out", str(R / f"B9_{cfg}_s{s+1}" / "scores.npz")],
                         "score_done.json", needs=[str(c)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="v9smoke"); ap.add_argument("--v9", required=True, help="the unpacked v9 bundle"); ap.add_argument("--runs", required=True); ap.add_argument("--v7runs", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--variants", required=True); ap.add_argument("--py", required=True); ap.add_argument("--sys-py", default=sys.executable)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--list", action="store_true")
    a = ap.parse_args(); q = Q9(a); q.build(); q.run()


if __name__ == "__main__":
    main()
