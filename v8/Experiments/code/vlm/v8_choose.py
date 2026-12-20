#!/usr/bin/env python3
"""v8 (V8_Protocol.md): choose a VLM adapter on the validation falls, then finish it after the single test scoring. CPU only.

choose  every candidate is NAME=SCORES_DIR=ADAPTER, where SCORES_DIR holds val_label_scores.npz of vlm_label_scores.py, or
        NAME=@CHOICE_JSON: the adapter chosen earlier, with its validation scores.
        A temperature is fitted on the validation scores of each candidate; the candidate with the highest type macro-F1
        per meteorite on the validation falls is written to OUT/choice.json (ties: the one listed first). Writing the
        choice twice is refused.
finish  reads test_label_scores.npz of the test scoring of the chosen adapter, applies the chosen temperature and writes
        OUT/test_probs.npz and OUT/test_scores.csv.

    python3 vlm/v8_choose.py choose --cand e1=RUNS/T3_val_e1=RUNS/T3/adapter_e1 ... --splits-dir splits --out RUNS/T3_choice
    python3 vlm/v8_choose.py finish --choice RUNS/T3_choice --test-scores RUNS/T3_test --splits-dir splits --out RUNS/T3_final
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v8eval as ev  # noqa: E402

PARTIAL = False


def load_scores(f, d):
    z = np.load(f, allow_pickle=True); labels = sorted(z["labels"])
    if PARTIAL:                                         # code tests only: images scored with --limit
        d = d.loc[[i for i in d.index if i in set(z["image_id"])]]
    return ev.align(z["image_id"], z["logp"], z["labels"], list(d.index), labels), labels, d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["choose", "finish"])
    ap.add_argument("--cand", action="append", default=[], help="NAME=SCORES_DIR=ADAPTER (choose)")
    ap.add_argument("--test-scores", default="", help="folder with test_label_scores.npz (finish)")
    ap.add_argument("--choice", default="", help="folder with choice.json (finish; default: --out)")
    ap.add_argument("--splits-dir", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true", help="code tests only: evaluate only the images that were scored")
    a = ap.parse_args(argv)
    global PARTIAL
    PARTIAL = a.partial
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S = ev.load_split(a.splits_dir, a.seed); groups = ev.group_map(a.splits_dir, a.seed)
    if a.command == "choose":
        dv = S[S.split == "val"]; rows = []; probs = {}
        for c in a.cand:
            name, rest = c.split("=", 1)
            if rest.startswith("@"):
                prev = json.loads(Path(rest[1:]).read_text())["chosen"]; sd, adapter = prev["scores_dir"], prev["adapter"]
            else:
                sd, adapter = rest.split("=", 1)
            V, labels, d = load_scores(Path(sd) / "val_label_scores.npz", dv); y = [labels.index(x) for x in d.fine_label]
            t = ev.fit_temperature(V, y); P = ev.softmax(V / t)
            rows.append({"name": name, "scores_dir": sd, "adapter": adapter, "T": t, **ev.scores(P, labels, d, groups)}); probs[name] = (P, labels, d)
        pd.DataFrame(rows).round(6).to_csv(out / "validation_scores.csv", index=False)
        ch = ev.choose(rows); ev.write_choice(out / "choice.json", ch, "type macro-F1 per meteorite, validation falls", len(rows))
        P, labels, d = probs[ch["name"]]; ev.save_probs(out / "val_probs.npz", d.index, P, labels, d.fine_label)
        print(pd.DataFrame(rows)[["name", ev.CRITERION, "type_accuracy_meteorite", "type_accuracy_image"]].round(3).to_string(index=False))
        print("chosen on validation:", ch["name"], ch["adapter"])
        return
    ch = json.loads((Path(a.choice or a.out) / "choice.json").read_text())["chosen"]
    if (out / "test_scores.csv").exists():
        raise SystemExit("test already finished once")
    dt = S[S.split == "test"]; T, labels, dt = load_scores(Path(a.test_scores) / "test_label_scores.npz", dt)
    P = ev.softmax(T / ch["T"]); ev.save_probs(out / "test_probs.npz", dt.index, P, labels, dt.fine_label)
    r = pd.DataFrame([{"name": ch["name"], **ev.scores(P, labels, dt, groups)}]); r.round(6).to_csv(out / "test_scores.csv", index=False)
    print("chosen on validation:", ch["name"]); print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
