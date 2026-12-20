#!/usr/bin/env python3
"""T1 of V8_Protocol.md: the VLM's 32-type answers combined with the whole-image Swin model (split 1). CPU only, no training.

Candidates, in this order: fusion p = w * Swin + (1 - w) * VLM for w = 0, 0.1, ..., 1, then the VLM renormalised over
Swin's top k types for k = 2, 3, 5, 8. Temperatures are fitted on the validation images. The candidate with the highest
type macro-F1 per meteorite on the validation falls is written to choice.json; only then, with --test, are the test
images scored, once.

    python3 scripts/v8_01_restricted_fusion.py --runs V7RUNS --splits splits --out results_local/T1_fusion
    python3 scripts/v8_01_restricted_fusion.py --runs V7RUNS --splits splits --out results_local/T1_fusion --test
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import v8eval as ev  # noqa: E402

VLM, SWIN = "V_masked_B0_only32", "S_resizeA_masked_B0"
WS = [round(0.1 * i, 1) for i in range(11)]
KS = [2, 3, 5, 8]


def load(runs, d, part):
    z = np.load(runs / f"{VLM}_{part}" / f"{part}_label_scores.npz", allow_pickle=True)
    s = np.load(runs / SWIN / f"{part}_logits.npz", allow_pickle=True)
    labels = sorted(z["labels"])
    V = ev.align(z["image_id"], z["logp"], z["labels"], list(d.index), labels)
    S = ev.align(s["image_id"], s["fine_logit_mean"], s["fine_labels"], list(d.index), labels)
    return V, S, labels


def candidate(c, V, S, tv, ts):
    pv, ps = ev.softmax(V / tv), ev.softmax(S / ts)
    if c["kind"] == "fusion":
        return c["w"] * ps + (1 - c["w"]) * pv
    top = np.argsort(-ps, axis=1, kind="stable")[:, :c["k"]]; m = np.zeros_like(pv); np.put_along_axis(m, top, 1, axis=1)
    q = pv * m
    return q / q.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    for x in ("--runs", "--splits", "--out"):
        ap.add_argument(x, required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args(); runs, out = Path(a.runs), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S0 = ev.load_split(a.splits, 0); groups = ev.group_map(a.splits, 0)
    dv = S0[S0.split == "val"]; Vv, Sv, labels = load(runs, dv, "val"); yv = [labels.index(x) for x in dv.fine_label]
    tv, ts = ev.fit_temperature(Vv, yv), ev.fit_temperature(Sv, yv)
    cands = [{"kind": "fusion", "w": w} for w in WS] + [{"kind": "shortlist", "k": k} for k in KS]
    # checks: w = 0 is the VLM alone, w = 1 is Swin alone, a shortlist of all 32 types is the VLM alone
    lab = np.array(labels)
    assert (candidate(cands[0], Vv, Sv, tv, ts).argmax(1) == Vv.argmax(1)).all()
    assert (candidate(cands[10], Vv, Sv, tv, ts).argmax(1) == Sv.argmax(1)).all()
    assert np.allclose(candidate({"kind": "shortlist", "k": 32}, Vv, Sv, tv, ts), ev.softmax(Vv / tv))
    if not a.test:
        if (out / "test_scores.csv").exists():
            raise SystemExit("already scored on test; the choice is final")
        rows = [{**c, **ev.scores(candidate(c, Vv, Sv, tv, ts), labels, dv, groups)} for c in cands]
        V = pd.DataFrame(rows); V.round(6).to_csv(out / "validation_scores.csv", index=False)
        ch = ev.choose(rows); ev.write_choice(out / "choice.json", {**ch, "T_vlm": tv, "T_swin": ts}, "type macro-F1 per meteorite, validation falls of split 1", len(rows))
        ev.save_probs(out / "val_probs.npz", dv.index, candidate(ch, Vv, Sv, tv, ts), labels, dv.fine_label)
        print(V.round(3).to_string(index=False)); print("chosen:", {k: ch[k] for k in ("kind", "w", "k") if k in ch and ch[k] == ch[k]})
        return
    ch = json.loads((out / "choice.json").read_text())["chosen"]
    if (out / "test_scores.csv").exists():
        raise SystemExit("test already scored once")
    dt = S0[S0.split == "test"]; Vt, St, lt = load(runs, dt, "test"); assert lt == labels
    c = {k: ch[k] for k in ("kind", "w", "k") if k in ch and ch[k] == ch[k]}
    P = candidate(c, Vt, St, ch["T_vlm"], ch["T_swin"]); ev.save_probs(out / "test_probs.npz", dt.index, P, labels, dt.fine_label)
    rows = [{"system": "T1 chosen", **c, **ev.scores(P, labels, dt, groups)},
            {"system": "VLM, 32 types (v7)", **ev.scores(ev.softmax(Vt / ch["T_vlm"]), labels, dt, groups)},
            {"system": "Swin, whole image (v7)", **ev.scores(ev.softmax(St / ch["T_swin"]), labels, dt, groups)}]
    T = pd.DataFrame(rows); T.round(6).to_csv(out / "test_scores.csv", index=False); print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
