#!/usr/bin/env python3
"""Resumable job queue for the v8 GPU runs (V8_Protocol.md), built on the v7 queue (run_queue.py: same skipping, logs, STOP file).

    python3 run_queue_v8.py --phases v8smoke ...      # ~30 min: every new code path on a few images
    python3 run_queue_v8.py --phases v8a ...          # T3 and T4a (training, validation, choice, test) and T2 probes, ~9 h
    python3 run_queue_v8.py --phases v8b ...          # T5 (starting adapter chosen on validation), ~4 h
    python3 run_queue_v8.py --phases v8c ...          # T4b, only once O.U. has approved the type descriptions, ~4.3 h
    python3 run_queue_v8.py --phases v8d ...          # confirmation of the best technique on splits 2 and 3, ~23 h

Paths: --v7 the unpacked v8 bundle (code/, scripts/, splits/, masks/, lookalike_pairs.csv, ...), --runs the v8 output folder,
--v7runs the v7 runs folder on Drive (read only: the v7 VLM adapter, its features and the Swin logits).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_queue import Q  # noqa: E402

B0 = "pairing_min50_seed0.csv"


class Q8(Q):
    def __init__(self, a):
        super().__init__(a)
        self.v7runs = Path(a.v7runs)

    def train8(self, phase, name, *extra, epochs=3):
        cmd = [self.a.py, "-u", "vlm/vlm_single_stage.py", "train", "--level", "fine", "--epochs", str(epochs), "--split-csv", str(self.spl / B0),
               "--images-dir", self.img("mask_all"), "--out-dir", str(self.runs / name), "--balance", "full", *extra]
        self.add(phase, name, "mask_all", cmd, "adapter/adapter_config.json", resume_from=self.runs / name / "trainer")

    def score(self, phase, name, adapter, es, needs, *extra):
        cmd = [self.a.py, "-u", "vlm/vlm_label_scores.py", "--adapter", str(adapter), "--split-csv", str(self.spl / B0), "--eval-split", es,
               "--images-dir", self.img("mask_all"), "--out-dir", str(self.runs / name), *extra]
        self.add(phase, name, "mask_all", cmd, "metrics.json", needs=needs)

    def choose(self, phase, name, cands, needs, *extra):
        cmd = [self.a.py, "-u", "vlm/v8_choose.py", "choose", *[x for c in cands for x in ("--cand", c)], "--splits-dir", str(self.spl), "--out", str(self.runs / name), *extra]
        self.add(phase, name, "orig", cmd, "choice.json", needs=needs)

    def finish(self, phase, name, test, *extra):
        cmd = [self.a.py, "-u", "vlm/v8_choose.py", "finish", "--choice", str(self.runs / test.replace("_test", "_choice")), "--out", str(self.runs / name),
               "--test-scores", str(self.runs / test), "--splits-dir", str(self.spl), *extra]
        self.add(phase, name, "orig", cmd, "test_scores.csv", needs=[str(self.runs / test / "metrics.json")])

    def readout(self, phase, T, adapters, *extra, limit=()):
        """score every candidate adapter on the validation falls, choose, score the chosen one on the test falls, finish"""
        names = []
        for k, ad in adapters:
            self.score(phase, f"{T}_val_{k}", ad, "val", [str(Path(ad) / "adapter_config.json")], *limit)
            names.append(f"{k}={self.runs / f'{T}_val_{k}'}={ad}")
        part = ["--partial"] if limit else []
        self.choose(phase, f"{T}_choice", names, [str(self.runs / f"{T}_val_{k}" / "metrics.json") for k, _ in adapters], *part)
        self.score(phase, f"{T}_test", self.runs / f"{T}_choice" / "choice.json", "test", [str(self.runs / f"{T}_choice" / "choice.json")], *limit)
        self.finish(phase, f"{T}_final", f"{T}_test", *part)

    def technique_sft(self, phase, T, *extra, epochs=3, limit=()):
        self.train8(phase, T, *extra, *(["--limit-per-split", limit[1]] if limit else []), epochs=epochs)
        self.readout(phase, T, [(f"e{e}", self.runs / T / f"adapter_e{e}") for e in range(1, epochs + 1)], limit=limit)

    def probe(self, phase, name, features, seeds, fuse, needs):
        cmd = [self.a.py, "-u", "vlm/vlm_feature_probe.py", "--features", str(features), "--splits-dir", str(self.spl), "--seeds", seeds,
               "--penalties", "1e-08,1e-07,1e-06,1e-05,0.0001,0.001,0.01,0.1", "--fuse-swin", fuse, "--out-dir", str(self.runs / name)]
        self.add(phase, name, "orig", cmd, "metrics.json", needs=needs)

    def build(self):
        R, V7 = self.runs, self.v7runs
        pairs, desc_draft, desc = self.v7 / "lookalike_pairs.csv", self.v7 / "type_descriptions_draft.csv", self.v7 / "type_descriptions.csv"
        swin = {0: V7 / "S_resizeA_masked_B0", 1: V7 / "I_basetest_s1", 2: V7 / "I_basetest_s2"}
        fuse = lambda seeds: ",".join(f"{s}={swin[s]}" for s in seeds)

        # v8smoke: every new path on 8 images per split (results are never reported)
        lim = ("--limit", "8")
        self.technique_sft("v8smoke", "smoke8_T3", epochs=2, limit=lim)
        self.train8("v8smoke", "smoke8_T4a", "--extra-questions", str(pairs), "--limit-per-split", "8", epochs=1)
        self.train8("v8smoke", "smoke8_T4b", "--extra-questions", str(desc_draft), "--allow-unapproved", "--limit-per-split", "8", epochs=1)
        self.add("v8smoke", "smoke8_T5", "mask_all", [self.a.py, "-u", "vlm/vlm_rl.py", "--adapter", str(R / "smoke8_T3_choice" / "choice.json"), "--split-csv", str(self.spl / B0),
                                                       "--images-dir", self.img("mask_all"), "--out-dir", str(R / "smoke8_T5"), "--limit", "16", "--checkpoints", "2", "--resume"],
                 "rl_done.json", needs=[str(R / "smoke8_T3_choice" / "choice.json")])
        self.score("v8smoke", "smoke8_T5_val_c1", R / "smoke8_T5" / "adapter_c1", "val", [str(R / "smoke8_T5" / "adapter_c1" / "adapter_config.json")], *lim)

        # v8a: T3, T4a, and T2 on the features that exist already
        self.technique_sft("v8a", "T3")
        self.technique_sft("v8a", "T4a", "--extra-questions", str(pairs))
        self.probe("v8a", "T2_probe_base", V7 / "V_feat_base", "0,1,2", fuse((0, 1, 2)), [str(V7 / "V_feat_base" / "features_done.json")])
        self.probe("v8a", "T2_probe_v7tuned", V7 / "V_feat_tuned", "0", fuse((0,)), [str(V7 / "V_feat_tuned" / "features_done.json")])
        self.vlm_features("v8a", "T2_feat_T3", R / "T3_choice" / "choice.json")
        self.jobs[-1]["needs"] = [str(R / "T3_choice" / "choice.json")]
        self.probe("v8a", "T2_probe_T3", R / "T2_feat_T3", "0", fuse((0,)), [str(R / "T2_feat_T3" / "features_done.json")])

        # v8b: T5 from the better of the v7 VLM and the chosen T3 model on validation
        self.choose("v8b", "T5_start", [f"v7={V7 / 'V_masked_B0_only32_val'}={V7 / 'V_masked_B0' / 'adapter'}", f"T3=@{R / 'T3_choice' / 'choice.json'}"],
                    [str(R / "T3_choice" / "choice.json"), str(V7 / "V_masked_B0_only32_val" / "val_label_scores.npz")])
        self.add("v8b", "T5", "mask_all", [self.a.py, "-u", "vlm/vlm_rl.py", "--adapter", str(R / "T5_start" / "choice.json"), "--split-csv", str(self.spl / B0),
                                            "--images-dir", self.img("mask_all"), "--out-dir", str(R / "T5"), "--resume"],
                 "rl_done.json", needs=[str(R / "T5_start" / "choice.json")])
        self.readout("v8b", "T5", [(f"c{c}", R / "T5" / f"adapter_c{c}") for c in (1, 2, 3)])
        self.vlm_features("v8b", "T2_feat_T5", R / "T5_choice" / "choice.json")
        self.jobs[-1]["needs"] = [str(R / "T5_choice" / "choice.json")]
        self.probe("v8b", "T2_probe_T5", R / "T2_feat_T5", "0", fuse((0,)), [str(R / "T2_feat_T5" / "features_done.json")])

        # v8c: T4b, only with the descriptions approved by O.U. (type_descriptions.csv; the training refuses unreviewed rows)
        n0 = len(self.jobs); self.technique_sft("v8c", "T4b", "--extra-questions", str(desc))
        self.jobs[n0]["needs"] = [str(desc)]

        # v8d: confirmation on splits 2 and 3 (seeds 1 and 2) of the technique with the highest criterion on split-1 validation
        # (19 Dec 2026: T2 on the v7 fine-tuned VLM, fused with Swin, 0.416; T4b not yet run). Same rules as on split 1: the v7 recipe
        # (as V_masked_B0: all types, 10 epochs, no balancing) trained on the split, its features, then the probe and the Swin weight
        # chosen on that split's validation falls before its test falls are scored. Split 2 finishes before split 3 starts.
        for s in (1, 2):
            vlm, feat = f"V_masked_B0_seed{s}", f"T2_feat_v7tuned_seed{s}"
            self.vlm_train("v8d", vlm, f"pairing_all_seed{s}.csv", "mask_all")
            self.vlm_features("v8d", feat, R / vlm / "adapter")
            self.probe("v8d", f"T2_probe_v7tuned_seed{s}", R / feat, str(s), fuse((s,)), [str(R / feat / "features_done.json")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="v8smoke")
    ap.add_argument("--v7", required=True, help="the unpacked v8 bundle")
    ap.add_argument("--runs", required=True); ap.add_argument("--v7runs", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--variants", required=True); ap.add_argument("--py", required=True)
    ap.add_argument("--sys-py", default=sys.executable); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    q = Q8(a); q.build(); q.run()


if __name__ == "__main__":
    main()
