#!/usr/bin/env python3
"""How much of the type can be predicted WITHOUT petrography? (brief 3.3, shortcut analysis)

Classifiers see only metadata that is visible in, or tied to, the image file, never the thin-section content:
  id_prefix   field-area code and season of the meteorite number burned into most images (e.g. 'MIL' + '09'
              from 'MIL 090294'); a VLM can read it, a CNN can learn its glyph shapes;
  image_size  pixel dimensions of the file (acquisition set-up / batch);
  file_style  naming-convention tokens of the file name with the meteorite number removed
              (e.g. '_2pt5x_', 'c2', '_xn', 'REF_30X', 'Thin_Section'), i.e. imaging batch;
  all         the three together.
Model: multinomial logistic regression (one-hot features, C = 1.0, class_weight=None), trained on the train split
and scored on the test split of each protocol. Baseline: always predict the most frequent training type.

    python3 07_metadata_shortcut_baselines.py --image-table audit/image_table.csv --hashes duplicates/image_hashes.csv \
        --split A=<swin_min50.csv> --split B=<pairing_min50_seed0.csv> --out shortcut_metadata.csv
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def id_prefix(sample_number: str) -> dict:
    m = re.match(r"([A-Z]+)\s*(\d{2})", str(sample_number).upper())
    return {"area=" + (m.group(1) if m else "?"): 1, "season=" + (m.group(2) if m else "?"): 1,
            "area_season=" + (m.group(1) + m.group(2) if m else "?"): 1}


def file_style(image_id: str, sample_number: str) -> dict:
    s = str(image_id)
    digits = re.sub(r"\D", "", str(sample_number))
    s = re.sub(digits, "#", s) if digits else s
    s = re.sub(r"^[A-Za-z]{3,4}(?=[ _#-]?#)", "AREA", s)
    toks = [t for t in re.split(r"[_\-. ()]+", s) if t]
    d = {"tok=" + t.lower(): 1 for t in toks}
    d["ext=" + s.rsplit(".", 1)[-1]] = 1
    d["upper_ext=" + str(s.rsplit(".", 1)[-1].isupper())] = 1
    return d


def feats(row, kind):
    d = {}
    if kind in ("id_prefix", "all"):
        d.update(id_prefix(row.sample_number))
    if kind in ("image_size", "all"):
        d["size=" + f"{row.width}x{row.height}"] = 1
    if kind in ("file_style", "all"):
        d.update(file_style(row.image_id, row.sample_number))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-table", required=True)
    ap.add_argument("--hashes", required=True)
    ap.add_argument("--split", action="append", required=True, help="NAME=path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = pd.read_csv(a.image_table, keep_default_na=False, dtype=str)
    h = pd.read_csv(a.hashes, keep_default_na=False, dtype=str)[["image_id", "width", "height"]]
    t = t.merge(h, on="image_id")
    rows = []
    for spec in a.split:
        name, path = spec.split("=", 1)
        sp = pd.read_csv(path, keep_default_na=False, dtype=str)[["image_id", "split"]]
        d = t.merge(sp, on="image_id")
        tr, te = d[d.split == "train"], d[d.split == "test"]
        for level in ("fine_label", "coarse_label"):
            maj = tr[level].value_counts().idxmax()
            labels = sorted(te[level].unique())
            rows.append({"protocol": name, "level": level, "features": "majority baseline",
                         "accuracy": (te[level] == maj).mean(),
                         "macro_f1": f1_score(te[level], [maj] * len(te), labels=labels, average="macro", zero_division=0),
                         "n_test": len(te)})
            for kind in ("id_prefix", "image_size", "file_style", "all"):
                v = DictVectorizer()
                Xtr = v.fit_transform([feats(r, kind) for r in tr.itertuples()])
                Xte = v.transform([feats(r, kind) for r in te.itertuples()])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, tr[level])
                p = clf.predict(Xte)
                rows.append({"protocol": name, "level": level, "features": kind,
                             "accuracy": float((p == te[level].values).mean()),
                             "macro_f1": float(f1_score(te[level], p, labels=labels, average="macro", zero_division=0)),
                             "n_test": len(te)})
    R = pd.DataFrame(rows)
    R.to_csv(a.out, index=False)
    pd.set_option("display.width", 160)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
