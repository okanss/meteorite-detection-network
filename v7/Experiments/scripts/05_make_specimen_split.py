#!/usr/bin/env python3
"""Specimen-disjoint (meteorite-disjoint) 70/15/15 partitions (brief 2.1) and their audit.

Grouping. Images are grouped so that no group crosses partitions:
  1. all images of one meteorite (ANSMET sample_id), whatever the illumination or magnification;
  2. meteorites that ANSMET lists as paired (basic_record.PAIR and the PAIRING field of the petrographic
     records), read from ALL 23,175 records so that two imaged stones linked through a third, un-imaged stone
     are joined too (pairing = fragments of one fall, i.e. the same material);
  3. meteorites that share an image file (three files are listed under both LAP 03840 and LAP 04840);
  4. meteorites whose images show the same field of view (exact copies, or near duplicates confirmed by
     geometric matching with annotation regions excluded; file from 02b_verify_duplicates.py).
Groups are connected components of these links (union-find).

Exclusions (Protocol B only; Protocol A files are not changed):
  - the three images listed under two meteorites with different types (LL6 vs R6): label ambiguous;
  - images that show the same field of view as an image filed under another meteorite with a different type
    (PRE 95401, L3.4 / PRE 95411, R3: two images each; probable file swap in the catalogue);
  - GRO06050slice.JPG: ANSMET describes it as a photograph of a slice, not a thin section.
Images without a recorded illumination (16 NASA photographs of ALH 81005) are kept.

Two grouping levels (--grouping):
  pairing   : links 1-4 (primary, "fall-disjoint"): no meteorite and no paired fragment of the same fall crosses
              partitions. Needed because 1,010 of the 1,092 CO3.05 images come from one ANSMET pairing group.
  meteorite : links 1, 3 and 4 only (meteorite-disjoint; paired stones may fall in different partitions).

Assignment (greedy stratified group assignment; groups are never split). Groups are visited from largest to
smallest (ties in a seeded random order). Each group goes to the partition (train/val/test) that minimises
    sum_t sqrt(N_t) * sum_p (share_{t,p} - target_p)^2   over the fine types t in the group
  + sum_c sqrt(N_c) * sum_p (share_{c,p} - target_p)^2   over its coarse groups c
  + 50 * sum_p (overall share_p - target_p)^2,
with targets 0.70/0.15/0.15 and shares computed after adding the group. A group larger than the type's whole
val or test target therefore goes to training. Seeds 0 (primary), 1 and 2 give three partitions.

Outputs (to --out-dir; G = pairing or meteorite):
  G_Split_Manifest.csv               one row per image: meteorite, group, partition for each seed, exclusions
  G_all_seed{S}.csv                  all eligible types (run_swin.py / densenet / VLM split format; subset column)
  G_min50_seed{S}.csv                the 32-type benchmark (types with >= 50 images in the whole collection)
  G_split_audit.csv                  overlap checks and partition sizes, per seed
  G_class_distribution_seed{S}.csv   images and meteorites per type and partition
  G_group_links.csv                  every link used to build the groups, with its reason
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def norm(name: str) -> str:
    """'LAP 02277', 'LAP02277', 'lap 02277' -> 'LAP02277'."""
    return re.sub(r"\s+", "", str(name)).upper()


TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}


def assign(elig: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = list(TARGET)
    N_t = elig.fine_label.value_counts().to_dict()
    N_c = elig.coarse_label.value_counts().to_dict()
    N = len(elig)
    cnt_t = {p: {} for p in parts}
    cnt_c = {p: {} for p in parts}
    tot = {p: 0 for p in parts}
    groups = []
    for gid, g in elig.groupby("group_id"):
        groups.append((len(g), rng.random(), gid, g.fine_label.value_counts().to_dict(), g.coarse_label.value_counts().to_dict()))
    groups.sort(key=lambda x: (-x[0], x[1]))
    where = {}
    for size, _, gid, ft, ct in groups:
        best, best_cost = None, None
        for p in parts:
            cost = 0.0
            for lab, n, Nd, cd in [(k, v, N_t, cnt_t) for k, v in ft.items()] + [(k, v, N_c, cnt_c) for k, v in ct.items()]:
                tot_l = Nd[lab]
                for q in parts:
                    share = (cd[q].get(lab, 0) + (n if q == p else 0)) / tot_l
                    cost += np.sqrt(tot_l) * (share - TARGET[q]) ** 2
            for q in parts:
                cost += 50 * ((tot[q] + (size if q == p else 0)) / N - TARGET[q]) ** 2
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = p, cost
        where[gid] = best
        tot[best] += size
        for k, v in ft.items():
            cnt_t[best][k] = cnt_t[best].get(k, 0) + v
        for k, v in ct.items():
            cnt_c[best][k] = cnt_c[best].get(k, 0) + v
    return elig.group_id.map(where).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--image-table", required=True)
    ap.add_argument("--duplicates", default=None, help="duplicate_pairs_verified.csv (same_field_of_view column)")
    ap.add_argument("--min50-types", required=True, help="class_counts.csv (in_min50 column)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--grouping", choices=["pairing", "meteorite"], default="pairing")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]

    t = pd.read_csv(a.image_table, dtype=str, keep_default_na=False)
    d = json.load(open(a.metadata))
    uf = UF()
    links = []
    # 1. every imaged meteorite is a node
    for m in t.meteorite_id.unique():
        uf.find(norm(m))
    # 2. pairing, from all records
    for s in (d["samples"] if a.grouping == "pairing" else []):
        me = norm(s.get("sample_id") or s.get("sample_number"))
        partners = set()
        pb = str((s.get("basic_record") or {}).get("PAIR") or "").strip()
        if pb:
            partners.add(pb)
        for r in s.get("petrographic_description_records") or []:
            for x in re.split(r"[;,]", str(r.get("PAIRING") or "")):
                if x.strip():
                    partners.add(x.strip())
        for p in partners:
            if norm(p) != me:
                uf.union(me, norm(p))
                links.append((me, norm(p), "ANSMET pairing"))
    # 3. shared files: the de-duplicated image table keeps one listing; recover the others from the metadata
    listed = {}
    for s in d["samples"]:
        for im in s.get("images", []):
            if im.get("image_category") == "ts":
                listed.setdefault(im.get("image_file"), set()).add(norm(s["sample_id"]))
    ambiguous_files = set()
    for f, ms in listed.items():
        if len(ms) > 1:
            ms = sorted(ms)
            for m2 in ms[1:]:
                uf.union(ms[0], m2)
                links.append((ms[0], m2, f"shared image file {f}"))
            labels = {str(s2.get("classification") or "").strip() for s2 in d["samples"] if norm(s2["sample_id"]) in ms}
            if len(labels) > 1:
                ambiguous_files.add(f)
    # 4. same field of view
    n_dup_links = 0
    if a.duplicates:
        P = pd.read_csv(a.duplicates, dtype={"meteorite_id_i": str, "meteorite_id_j": str})
        P = P[P.same_field_of_view.astype(str).str.lower().isin(["true", "1"]) & (P.meteorite_id_i != P.meteorite_id_j)]
        for _, r in P.iterrows():
            uf.union(norm(r.meteorite_id_i), norm(r.meteorite_id_j))
            links.append((norm(r.meteorite_id_i), norm(r.meteorite_id_j), f"same field of view {r.image_id_i} / {r.image_id_j}"))
            n_dup_links += 1
    pd.DataFrame(links, columns=["meteorite_a", "meteorite_b", "reason"]).drop_duplicates().to_csv(out / f"{a.grouping}_group_links.csv", index=False)

    t["group_id"] = [uf.find(norm(m)) for m in t.meteorite_id]
    t["excluded_reason"] = ""
    t.loc[t.image_file.isin(ambiguous_files) | t.image_id.isin(ambiguous_files), "excluded_reason"] = "listed under two meteorites with different types"
    t.loc[t.description.str.contains("Slice", case=False), "excluded_reason"] = "not a thin section (photograph of a slice)"
    if a.duplicates:  # same field of view under two meteorites with DIFFERENT types: label cannot be trusted
        P = pd.read_csv(a.duplicates)
        P = P[P.same_field_of_view.astype(str).str.lower().isin(["true", "1"]) & (P.meteorite_id_i != P.meteorite_id_j)
              & (P.fine_label_i != P.fine_label_j)]
        bad = set(P.image_id_i) | set(P.image_id_j)
        t.loc[t.image_id.isin(bad), "excluded_reason"] = "same field of view as an image of another meteorite with a different type"
    keep50 = set(pd.read_csv(a.min50_types).query("in_min50").fine_label)
    t["subset"] = np.where(t.fine_label.isin(keep50), "min50", "rare")
    elig = t[t.excluded_reason == ""].copy()

    audit = []
    gsize = elig.groupby("group_id").agg(n_images=("image_id", "size"), n_met=("meteorite_id", "nunique"),
                                         n_types=("fine_label", "nunique"))
    audit += [("all", "eligible images", len(elig)), ("all", "excluded images", int((t.excluded_reason != "").sum())),
              ("all", "meteorites (eligible)", elig.meteorite_id.nunique()), ("all", "groups", len(gsize)),
              ("all", "groups with > 1 meteorite", int((gsize.n_met > 1).sum())),
              ("all", "meteorites in multi-meteorite groups", int(gsize.loc[gsize.n_met > 1, "n_met"].sum())),
              ("all", "largest group: images", int(gsize.n_images.max())),
              ("all", "largest group: meteorites", int(gsize.n_met.max())),
              ("all", "groups containing > 1 fine type", int((gsize.n_types > 1).sum())),
              ("all", "same-field-of-view links across meteorites", n_dup_links)]

    for seed in seeds:
        elig[f"split_seed{seed}"] = assign(elig, seed)
        # audit: overlaps
        for key in ("meteorite_id", "group_id", "image_id"):
            sets = {p: set(elig.loc[elig[f"split_seed{seed}"] == p, key]) for p in ("train", "val", "test")}
            for p1, p2 in (("train", "val"), ("train", "test"), ("val", "test")):
                audit.append((f"seed{seed}", f"{key} overlap {p1}-{p2}", len(sets[p1] & sets[p2])))
        if a.duplicates:
            P = pd.read_csv(a.duplicates)
            P = P[P.same_field_of_view.astype(str).str.lower().isin(["true", "1"])]
            sp = dict(zip(elig.image_id, elig[f"split_seed{seed}"]))
            cross = sum(1 for i, j in zip(P.image_id_i, P.image_id_j) if i in sp and j in sp and sp[i] != sp[j])
            audit.append((f"seed{seed}", "same-field-of-view pairs across partitions", cross))
        for sub, df in (("all types", elig), ("32-type benchmark", elig[elig.subset == "min50"])):
            n = len(df)
            for p in ("train", "val", "test"):
                q = df[df[f"split_seed{seed}"] == p]
                audit.append((f"seed{seed}", f"{sub}: {p} images", len(q)))
                audit.append((f"seed{seed}", f"{sub}: {p} image share", round(len(q) / n, 4)))
                audit.append((f"seed{seed}", f"{sub}: {p} meteorites", q.meteorite_id.nunique()))
                audit.append((f"seed{seed}", f"{sub}: {p} types", q.fine_label.nunique()))
                audit.append((f"seed{seed}", f"{sub}: {p} coarse groups", q.coarse_label.nunique()))
        # class distribution
        rows = []
        for (fine, coarse), g in elig.groupby(["fine_label", "coarse_label"]):
            r = {"fine_label": fine, "coarse_label": coarse, "subset": g.subset.iloc[0],
                 "images": len(g), "meteorites": g.meteorite_id.nunique(), "groups": g.group_id.nunique()}
            for p in ("train", "val", "test"):
                q = g[g[f"split_seed{seed}"] == p]
                r[f"{p}_images"] = len(q)
                r[f"{p}_meteorites"] = q.meteorite_id.nunique()
            r["test_share"] = round(r["test_images"] / r["images"], 3)
            r["status"] = ("absent from training" if r["train_images"] == 0 else
                           "absent from test" if r["test_images"] == 0 else
                           "< 3 test meteorites" if r["test_meteorites"] < 3 else "ok")
            rows.append(r)
        cd = pd.DataFrame(rows).sort_values("images", ascending=False)
        cd.to_csv(out / f"{a.grouping}_class_distribution_seed{seed}.csv", index=False)
        for sub, q in (("32-type benchmark", cd[cd.subset == "min50"]), ("all types", cd)):
            for st in ("ok", "< 3 test meteorites", "absent from test", "absent from training"):
                audit.append((f"seed{seed}", f"{sub}: types {st}", int((q.status == st).sum())))
            audit.append((f"seed{seed}", f"{sub}: max |test share - 0.15| over types", round(float((q.test_share - 0.15).abs().max()), 3)))
        # split files in the format of the existing training scripts
        cols = ["image_id", "image_file", "sample_number", "coarse_label", "fine_label", "split", "subset",
                "meteorite_id", "group_id", "illumination"]
        f_all = elig.assign(split=elig[f"split_seed{seed}"])[cols]
        f_all.to_csv(out / f"{a.grouping}_all_seed{seed}.csv", index=False)
        f_all[f_all.subset == "min50"].to_csv(out / f"{a.grouping}_min50_seed{seed}.csv", index=False)

    man = t.merge(elig[["image_id"] + [f"split_seed{s}" for s in seeds]], on="image_id", how="left")
    for s in seeds:
        man[f"split_seed{s}"] = man[f"split_seed{s}"].fillna("excluded")
    man[["image_id", "meteorite_id", "sample_number", "group_id", "coarse_label", "fine_label", "subset", "illumination",
         "excluded_reason"] + [f"split_seed{s}" for s in seeds]].to_csv(out / f"{a.grouping}_Split_Manifest.csv", index=False)
    A = pd.DataFrame(audit, columns=["scope", "check", "value"])
    A.to_csv(out / f"{a.grouping}_split_audit.csv", index=False)
    pd.set_option("display.width", 160)
    print(A.to_string(index=False))


if __name__ == "__main__":
    main()
