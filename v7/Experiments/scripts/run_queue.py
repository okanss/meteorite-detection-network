#!/usr/bin/env python3
"""Resumable job queue for every v7 GPU run (Colab or any single-GPU machine).

Jobs run one after another. A job is skipped when its output marker exists, so after a disconnect you simply run
the queue again: finished jobs are skipped, the Swin job that was cut off continues from its last epoch (--resume),
the VLM training continues from its last epoch checkpoint, and VLM scoring continues from the last answered image.
Create a file named STOP in the runs folder to stop after the current job.

    python3 run_queue.py --phases smoke            # ~20 min: every code path on a few images + real epoch timings
    python3 run_queue.py --phases 1,2              # the full plan
    python3 run_queue.py --phases 3                # four VLM label checks, then the extra VLM run on original (unmasked) images
    python3 run_queue.py --phases 4,5              # better results on unseen falls: training setups compared on validation, then test
    python3 run_queue.py --phases 6                # two VLM tests without training: answers limited to the 32 types; types from its internal features
    python3 run_queue.py --phases 1,2 --list       # show what is done / pending, run nothing

Paths (all can be changed): --v7 the unpacked bundle (code/, scripts/, splits/, masks/), --runs the output folder
(put it on Google Drive), --images the original images, --variants where the masked image sets are built,
--py the Python of the training environment, --sys-py a Python with OpenCV for building the image variants.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ECHO = re.compile(r"^(epoch \d|resuming|training already|evaluating checkpoint|scoring split|\s*\d+/\d+ answered|explained \d|"
                  r"saved adapter|\s*check \d|CHECK FAILED|chosen on validation|\s*split  images|\s*[012]  +77\d|free answers|scoring split|.*Error|Traceback|.*FAILED|cached \d|\{'loss')")


def utc():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Q:
    def __init__(self, a):
        self.a = a
        self.v7, self.runs = Path(a.v7), Path(a.runs)
        self.code, self.spl = self.v7 / "code", self.v7 / "splits"
        self.runs.mkdir(parents=True, exist_ok=True)
        (self.runs / "logs").mkdir(exist_ok=True)
        self.status = self.runs / "jobs_status.csv"
        self.jobs = []

    # ------------------------------------------------------------------ job builders
    def img(self, variant):
        return self.a.images if variant == "orig" else str(Path(self.a.variants) / variant)

    def add(self, phase, name, variant, cmd, marker, needs=None, resume_from=None):
        self.jobs.append(dict(phase=phase, name=name, variant=variant, cmd=cmd, marker=self.runs / name / marker,
                              needs=needs or [], resume_from=resume_from))

    def swin(self, phase, name, split, variant, *extra, epochs=None):
        ep = epochs or self.a.swin_epochs
        cmd = [self.a.py, "-u", "swin/run_swin.py", "--split-csv", str(self.spl / split), "--images-dir", self.img(variant),
               "--out-dir", str(self.runs / name), "--amp", "--cache-images", "--seed", "42", "--resume",
               "--epochs", str(ep), "--num-workers", str(self.a.workers), *extra]
        self.add(phase, name, variant, cmd, "metrics.json")

    def swin_eval(self, phase, name, ckpt, split, variant, *extra, needs=None):
        cmd = [self.a.py, "-u", "swin/run_swin.py", "--eval-only", "--checkpoint", str(ckpt), "--split-csv", str(self.spl / split),
               "--images-dir", self.img(variant), "--out-dir", str(self.runs / name), "--amp", "--num-workers", str(self.a.workers), *extra]
        self.add(phase, name, variant, cmd, "metrics.json", needs=needs or [str(ckpt)])

    def densenet(self, phase, name, split, variant, task, *extra):
        cmd = [self.a.py, "-u", "densenet/train_densenet.py", "--recipe", "flat", "--task", task, "--split-csv", str(self.spl / split),
               "--images-dir", self.img(variant), "--out-dir", str(self.runs / name), "--seed", "42",
               "--num-workers", str(self.a.workers), *extra]
        self.add(phase, name, variant, cmd, "metrics.json")

    def vlm_train(self, phase, name, split, variant, *extra, epochs=10):
        cmd = [self.a.py, "-u", "vlm/vlm_single_stage.py", "train", "--level", "fine", "--epochs", str(epochs),
               "--split-csv", str(self.spl / split), "--images-dir", self.img(variant), "--out-dir", str(self.runs / name), *extra]
        # --resume is added when the job starts, and only if a complete epoch checkpoint exists (see checkpoint_ready)
        self.add(phase, name, variant, cmd, "adapter/adapter_config.json", resume_from=self.runs / name / "trainer")

    def vlm_eval(self, phase, name, adapter, split, variant, es, *extra):
        cmd = [self.a.py, "-u", "vlm/vlm_single_stage.py", "eval", "--level", "fine", "--adapter", str(adapter),
               "--split-csv", str(self.spl / split), "--eval-split", es, "--images-dir", self.img(variant),
               "--out-dir", str(self.runs / name), *extra]
        self.add(phase, name, variant, cmd, "metrics.json", needs=[str(Path(adapter) / "adapter_config.json")])

    def vlm_only32(self, phase, name, adapter, variant, es, free, *extra):
        """the same VLM, its answer limited to the 32 types of the Swin models (likelihood of each type name; no training)"""
        cmd = [self.a.py, "-u", "vlm/vlm_label_scores.py", "--adapter", str(adapter), "--split-csv", str(self.spl / "pairing_min50_seed0.csv"), "--eval-split", es,
               "--images-dir", self.img(variant), "--out-dir", str(self.runs / name), "--free-answers", str(self.runs / free / "answers.csv"), *extra]
        self.add(phase, name, variant, cmd, "metrics.json", needs=[str(Path(adapter) / "adapter_config.json"), str(self.runs / free / "answers.csv")])

    def vlm_features(self, phase, name, adapter, *extra):
        cmd = [self.a.py, "-u", "vlm/vlm_features.py", "--adapter", str(adapter), "--split-csv", str(self.spl / "pairing_min50_seed0.csv"), "--images-dir", self.img("mask_all"),
               "--out-dir", str(self.runs / name), *extra]
        self.add(phase, name, "mask_all", cmd, "features_done.json", needs=[] if str(adapter) == "none" else [str(Path(adapter) / "adapter_config.json")])

    def shap(self, phase, name, split, n_images, n_samples, run_orig, run_masked, *extra):
        cmd = [self.a.py, "-u", "explain/shap_eval.py", "--split-csv", str(self.spl / split), "--images-dir", self.a.images,
               "--masks-dir", str(self.v7 / "masks" / "masks"),
               "--model", f"orig={self.runs / run_orig}:{self.a.images}",
               "--model", f"masked={self.runs / run_masked}:{Path(self.a.variants) / 'mask_all'}",
               "--out-dir", str(self.runs / name), "--n-images", str(n_images), "--n-samples", str(n_samples), "--amp", *extra]
        self.add(phase, name, "mask_all", cmd, "metrics.json",
                 needs=[str(self.runs / run_orig / "metrics.json"), str(self.runs / run_masked / "metrics.json")])

    def improve(self, name, seed, variant, *extra):
        """A setup of improvement steps 2-3: trained as usual, then scored on the VALIDATION images only."""
        self.swin("4", name, f"pairing_min50_seed{seed}.csv", variant, "--eval-split", "val", *extra)

    def score_selected(self, name, seed, which):
        """Test scoring of the setup that 11_select_improvement.py chose (or of the baseline); known only when the job starts."""
        sel = self.runs / "improve_selection" / "selection.json"

        def resolve():
            s = json.loads(sel.read_text())
            folder, variant, opts = ((s["folders"][seed], s["variant"], s["options"]) if which == "chosen"
                                     else (s["baseline_folders"][seed], "mask_all", ["--input", "resize"]))
            return variant, [self.a.py, "-u", "swin/run_swin.py", "--eval-only", "--checkpoint", str(self.runs / folder / "best_model.pth"),
                             "--split-csv", str(self.spl / f"pairing_min50_seed{seed}.csv"), "--images-dir", self.img(variant),
                             "--out-dir", str(self.runs / name), "--amp", "--num-workers", str(self.a.workers), *opts]
        self.add("5", name, "orig", None, "metrics.json", needs=[str(sel)])
        self.jobs[-1]["resolve"] = resolve

    # ------------------------------------------------------------------ the plan
    def build(self):
        B0, BA, BM = "pairing_min50_seed0.csv", "pairing_all_seed0.csv", "meteorite_min50_seed0.csv"
        A50, AALL = "swin_min50.csv", "swin_all.csv"
        R = self.runs
        # smoke: every code path on a few images, plus one real Swin epoch for timing
        sm = ["--limit-per-split", "16"]
        self.swin("smoke", "smoke_swin", B0, "mask_all", *sm, "--consistency-weight", "0.5", epochs=2)
        self.swin("smoke", "smoke_swin_resize", B0, "mask_all", *sm, "--input", "resize", epochs=1)
        self.swin_eval("smoke", "smoke_swin_eval", R / "smoke_swin" / "best_model.pth", B0, "orig", *sm, "--time-images", "20")
        self.densenet("smoke", "smoke_densenet", B0, "mask_all", "fine", "--epochs", "1", *sm)
        self.vlm_train("smoke", "smoke_vlm", BA, "mask_all", "--limit-per-split", "8", epochs=1)
        self.vlm_eval("smoke", "smoke_vlm_eval", R / "smoke_vlm" / "adapter", BA, "mask_all", "val", "--limit-per-split", "8")
        # continues the 1-epoch smoke VLM to 2 epochs from its checkpoint: tests the resume path on the GPU
        self.add("smoke", "smoke_vlm_resume", "mask_all",
                 [self.a.py, "-u", "vlm/vlm_single_stage.py", "train", "--level", "fine", "--epochs", "2", "--split-csv", str(self.spl / BA),
                  "--images-dir", self.img("mask_all"), "--out-dir", str(R / "smoke_vlm_resume"), "--limit-per-split", "8"],
                 "adapter/adapter_config.json", needs=[str(R / "smoke_vlm" / "trainer" / "checkpoint-1" / "trainer_state.json")],
                 resume_from=R / "smoke_vlm_resume" / "trainer")
        self.jobs[-1]["seed_from"] = R / "smoke_vlm" / "trainer" / "checkpoint-1"
        self.shap("smoke", "smoke_shap", B0, 2, 30, "smoke_swin", "smoke_swin")
        self.swin("smoke", "timing_swin_1epoch", B0, "mask_all", epochs=1)
        self.swin("smoke", "smoke_improve", B0, "mask_all", *sm, "--input", "resize", "--balance-type", "0.5", "--balance-fall", "0.5",
                  "--aug", "thin", "--eval-split", "val", epochs=1)
        self.swin("smoke", "smoke_scale", B0, "mask_all_um", *sm, "--eval-split", "val", epochs=1)
        # phase 1 (mandatory)
        self.swin("1", "S_E5_masked_B0", B0, "mask_all", "--time-images", "200")
        self.vlm_train("1", "V_masked_B0", BA, "mask_all")
        self.vlm_eval("1", "V_masked_B0_val", R / "V_masked_B0" / "adapter", BA, "mask_all", "val")
        self.vlm_eval("1", "V_masked_B0_test", R / "V_masked_B0" / "adapter", BA, "mask_all", "test")
        self.swin("1", "S_E2_orig_B0", B0, "orig", "--time-images", "200")
        self.swin("1", "S_E7_annot_B0", B0, "annot_only")
        self.swin("1", "S_E6_annot_A", A50, "annot_only")
        self.swin("1", "S_E8_random_B0", B0, "random_mask")
        self.swin("1", "S_E1_orig_A", A50, "orig")
        self.densenet("1", "D_masked_B0_fine", B0, "mask_all", "fine")
        self.densenet("1", "D_masked_B0_coarse", B0, "mask_all", "coarse")
        self.densenet("1", "D_orig_B0_fine", B0, "orig", "fine")
        self.swin_eval("1", "S_E2_testmask", R / "S_E2_orig_B0" / "best_model.pth", B0, "mask_all")
        self.swin_eval("1", "S_E2_testq95", R / "S_E2_orig_B0" / "best_model.pth", B0, "q95")
        self.swin_eval("1", "S_E1_testmask", R / "S_E1_orig_A" / "best_model.pth", A50, "mask_all")
        self.swin_eval("1", "S_E5_testorig", R / "S_E5_masked_B0" / "best_model.pth", B0, "orig")
        for ck in ("C_swin_e09", "C_swin_e30"):
            self.swin_eval("1", f"A_{ck}_test", Path(self.a.ckpt_dir) / ck / "best_model.pth", A50, "orig")
        self.vlm_eval("1", "VA_testmask_test", Path(self.a.v2_adapter), AALL, "mask_all", "test")
        # phase 2 (methodological)
        self.swin("2", "S_resizeA_masked_B0", B0, "mask_all", "--input", "resize", "--time-images", "200")
        self.swin_eval("2", "S_patchD_masked_B0", R / "S_E5_masked_B0" / "best_model.pth", B0, "mask_all", "--input", "resize")
        self.swin("2", "S_flat_masked_B0", B0, "mask_all", "--alpha", "0")
        self.swin("2", "S_coarse_masked_B0", B0, "mask_all", "--alpha", "1", "--select-on", "coarse")
        self.swin("2", "S_hier02_masked_B0", B0, "mask_all", "--consistency-weight", "0.2")
        self.swin("2", "S_hier05_masked_B0", B0, "mask_all", "--consistency-weight", "0.5")
        self.shap("2", "X_shap_B0", B0, 100, 400, "S_E2_orig_B0", "S_E5_masked_B0")
        self.swin("2", "S_E3_maskid_B0", B0, "mask_id")
        self.swin("2", "S_E4_maskscale_B0", B0, "mask_scale")
        self.swin("2", "S_E9_gray_B0", B0, "gray")
        self.swin("2", "S_E10_cnorm_B0", B0, "colornorm")
        self.swin("2", "S_metdisj_masked", BM, "mask_all")
        for s in (1, 2):
            self.swin("2", f"S_E5_masked_B0_seed{s}", f"pairing_min50_seed{s}.csv", "mask_all")
            self.densenet("2", f"D_masked_B0_fine_seed{s}", f"pairing_min50_seed{s}.csv", "mask_all", "fine")

        # phase 3, control checks for VA_testmask_test: is the drop of the December VLM (V2) caused by the missing labels, or by
        # re-saving the images as JPEG (q95: labels visible, nothing covered) or by covered areas as such (random_mask: boxes of
        # the same sizes placed away from the labels, labels visible)?
        self.vlm_eval("3", "VA_testq95_test", Path(self.a.v2_adapter), AALL, "q95", "test")
        self.vlm_eval("3", "VA_testrandom_test", Path(self.a.v2_adapter), AALL, "random_mask", "test")
        # direct label tests of V2: only the labels visible (rock covered), and only the number and other text covered (scale bar visible)
        self.vlm_eval("3", "VA_testannot_test", Path(self.a.v2_adapter), AALL, "annot_only", "test")
        self.vlm_eval("3", "VA_testid_test", Path(self.a.v2_adapter), AALL, "mask_id", "test")
        # phase 3, extra VLM run: same split and recipe as V_masked_B0, original images with the burned-in labels visible.
        # V2 -> V_orig_B0 changes only the split; V_orig_B0 -> V_masked_B0 changes only the masking.
        self.vlm_train("3", "V_orig_B0", BA, "orig")
        self.vlm_eval("3", "V_orig_B0_val", R / "V_orig_B0" / "adapter", BA, "orig", "val")
        self.vlm_eval("3", "V_orig_B0_test", R / "V_orig_B0" / "adapter", BA, "orig", "test")

        # phase 4 (improvement steps 2 and 3): whole-image Swin unless noted, all on three splits, scored on validation only
        whole, half, full = ["--input", "resize"], ["--balance-type", "0.5", "--balance-fall", "0.5"], ["--balance-type", "0", "--balance-fall", "0"]
        for s in (1, 2):                                   # split 0 is S_resizeA_masked_B0
            self.improve(f"I_base_s{s}", s, "mask_all", *whole)
        for s in (0, 1, 2):
            self.improve(f"I_bal_s{s}", s, "mask_all", *whole, *half)
            self.improve(f"I_balfull_s{s}", s, "mask_all", *whole, *full)
            self.improve(f"I_aug_s{s}", s, "mask_all", *whole, "--aug", "thin")
            self.improve(f"I_balaug_s{s}", s, "mask_all", *whole, *half, "--aug", "thin")
        for s in (0, 1, 2):
            self.improve(f"I_scale_s{s}", s, "mask_all_um")     # patch Swin
        need = ["S_resizeA_masked_B0", "S_E5_masked_B0", "S_E5_masked_B0_seed1", "S_E5_masked_B0_seed2"] + [j["name"] for j in self.jobs if j["phase"] == "4"]
        self.add("4", "improve_selection", "orig", [self.a.py, "-u", str(self.v7 / "scripts" / "11_select_improvement.py"), "--runs", str(R),
                                                    "--splits", str(self.spl), "--out", str(R / "improve_selection")],
                 "selection.json", needs=[str(R / n / "val_logits.npz") for n in need])
        # phase 5: the chosen setup and the baseline, scored once on the test falls of the three splits
        for s in (0, 1, 2):
            self.score_selected(f"I_final_s{s}", s, "chosen")
            self.score_selected(f"I_basetest_s{s}", s, "baseline")

        # phase 6 (added 17 Dec), no training: (1) the masked VLM with its answer limited to the 32 types, nothing to choose; (2) internal features.
        # The first job repeats it on 16 validation images, so that a problem shows up within minutes.
        self.vlm_only32("6", "smoke_vlm_only32", R / "V_masked_B0" / "adapter", "mask_all", "val", "V_masked_B0_val", "--limit", "16")
        self.vlm_only32("6", "V_masked_B0_only32_val", R / "V_masked_B0" / "adapter", "mask_all", "val", "V_masked_B0_val")
        self.vlm_only32("6", "V_masked_B0_only32_test", R / "V_masked_B0" / "adapter", "mask_all", "test", "V_masked_B0_test")
        # types from the VLM's internal features: the original model (its features don't depend on a split: all three splits) and the
        # fine-tuned one (it has seen the training images of split 1 only)
        self.vlm_features("6", "smoke_vlm_features", "none", "--limit", "8")
        for n, ad, sd, free in (("V_feat_base", "none", "0,1,2", ""), ("V_feat_tuned", R / "V_masked_B0" / "adapter", "0", "V_masked_B0_val")):
            self.vlm_features("6", n, ad, *(["--free-answers", str(R / free / "answers.csv")] if free else []))
            self.add("6", f"{n}_probe", "orig", [self.a.py, "-u", "vlm/vlm_feature_probe.py", "--features", str(R / n), "--splits-dir", str(self.spl), "--seeds", sd,
                                                 "--out-dir", str(R / f"{n}_probe")], "metrics.json", needs=[str(R / n / "features_done.json")])

    # ------------------------------------------------------------------ running
    @staticmethod
    def checkpoint_ready(trainer_dir):
        """True if an epoch checkpoint can be resumed. A checkpoint that was cut off while being written is renamed, not deleted,
        so that the trainer falls back to the one before it."""
        ok = False
        for c in sorted(Path(trainer_dir).glob("checkpoint-*")):
            files = [c / "trainer_state.json", c / "optimizer.pt", c / "scheduler.pt", c / "adapter_model.safetensors"]
            if all(f.exists() and f.stat().st_size > 0 for f in files):
                ok = True
            else:
                c.rename(c.with_name("incomplete-" + c.name))
                print(f"    {c.name} is incomplete: renamed, not used", flush=True)
        return ok

    def variant_ready(self, v):
        if v == "orig":
            return True
        d = Path(self.a.variants) / v
        return d.is_dir() and sum(1 for _ in d.iterdir()) >= 7555

    def build_variant(self, v):
        log = self.runs / "logs" / f"variant_{v}.log"
        print(f"{utc()}  building image variant '{v}' (a few minutes)", flush=True)
        cmd = [self.a.sys_py, "-I", str(self.v7 / "scripts" / "04_make_masked_images.py"), "--images-dir", self.a.images,
               "--masks-dir", str(self.v7 / "masks" / "masks"), "--elements", str(self.v7 / "masks" / "annotation_elements.csv"),
               "--out-root", self.a.variants, "--variants", v, "--scale-csv", str(self.v7 / "scale" / "physical_scale.csv"), "--workers", str(os.cpu_count() or 4)]
        with open(log, "a") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0 or not self.variant_ready(v):
            raise RuntimeError(f"building variant {v} failed: see {log}")

    def record(self, row):
        new = not self.status.exists()
        with open(self.status, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def run(self):
        phases = self.a.phases.split(",")
        todo = [j for ph in dict.fromkeys(phases) for j in self.jobs if j["phase"] == ph]  # phases run in the order given
        done = [j for j in todo if j["marker"].exists()]
        print(f"{len(todo)} jobs in phases {phases}: {len(done)} already done, {len(todo) - len(done)} to run")
        if self.a.list:
            for j in todo:
                missing = [n for n in j["needs"] if not Path(n).exists()]
                st = "done" if j["marker"].exists() else ("waiting for " + ", ".join(Path(m).parent.name for m in missing) if missing else "pending")
                print(f"  [{j['phase']}] {j['name']:28s} {st}")
            return
        failed = []
        for j in todo:
            if (self.runs / "STOP").exists():
                print("STOP file found: stopping."); break
            if j["marker"].exists():
                continue
            missing = [n for n in j["needs"] if not Path(n).exists()]
            if missing:
                print(f"{utc()}  SKIP {j['name']}: missing {missing[0]}"); continue
            if j.get("resolve"):
                j["variant"], j["cmd"] = j["resolve"]()
            if not self.variant_ready(j["variant"]):
                self.build_variant(j["variant"])
            if j.get("seed_from") and not Path(j["resume_from"]).exists():
                shutil.copytree(j["seed_from"], Path(j["resume_from"]) / Path(j["seed_from"]).name)
            if j["resume_from"] and self.checkpoint_ready(j["resume_from"]):
                j["cmd"].append("--resume")
                print(f"    {j['name']}: continuing from the last epoch checkpoint", flush=True)
            log = self.runs / "logs" / f"{j['name']}.log"
            print(f"{utc()}  START {j['name']}  (log: {log})", flush=True)
            t0 = time.time()
            with open(log, "a") as f:
                f.write(f"\n===== {utc()} {' '.join(map(str, j['cmd']))}\n")
                p = subprocess.Popen(list(map(str, j["cmd"])), cwd=self.code, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
                for line in p.stdout:
                    f.write(line)
                    if ECHO.match(line.strip()):
                        print("    " + line.rstrip()[:160], flush=True)
                rc = p.wait()
            mins = (time.time() - t0) / 60
            ok = rc == 0 and j["marker"].exists()
            print(f"{utc()}  {'DONE' if ok else 'FAILED'} {j['name']}  ({mins:.1f} min)", flush=True)
            if not ok:
                failed.append(j["name"])
                print("    last lines of the log:\n" + "".join("      " + l for l in open(log).readlines()[-15:]))
            self.record({"name": j["name"], "phase": j["phase"], "finished_utc": utc(), "minutes": round(mins, 1),
                         "returncode": rc, "ok": ok})
        left = [j["name"] for j in todo if not j["marker"].exists()]
        print(f"\n{utc()}  queue finished. failed this session: {failed or 'none'}; still not done: {left or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="smoke")
    ap.add_argument("--v7", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--py", required=True)
    ap.add_argument("--sys-py", default=sys.executable)
    ap.add_argument("--ckpt-dir", default="", help="folder with C_swin_e09/ and C_swin_e30/ best_model.pth (December reruns)")
    ap.add_argument("--v2-adapter", default="", help="the V2 VLM adapter folder (December RunPod run)")
    ap.add_argument("--swin-epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    q = Q(a)
    q.build()
    q.run()


if __name__ == "__main__":
    main()
