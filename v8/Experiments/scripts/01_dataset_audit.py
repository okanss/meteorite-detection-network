#!/usr/bin/env python3
"""Dataset audit for the v7 revision (task 12 of the revision brief).

Reads the ANSMET metadata snapshot (antarctic_full_dataset.json, generated 2026-03-10 from
https://curator.jsc.nasa.gov/rest/antmetapi/samples) and the image archive listing, and checks every
dataset count quoted in the manuscript against them.

    python3 01_dataset_audit.py --metadata <antarctic_full_dataset.json> --images-dir <flat image folder> --out-dir <dir>

Writes:
    image_table.csv         one row per distinct thin-section image (labels, meteorite, illumination, pairing)
    class_counts.csv        images and distinct meteorites per fine type (all 173 types)
    dataset_audit_counts.csv   each manuscript count, the value found, and the rule used
    illumination_unassigned.csv  images whose illumination could not be read from the metadata
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ILLUM_DESC = [  # (pattern in the ANSMET DESCRIPTION field, label)
    (re.compile(r"cross[- ]?polari[sz]ed", re.I), "XPL"),
    (re.compile(r"plane[- ]?polari[sz]ed", re.I), "PPL"),
    (re.compile(r"reflected", re.I), "RL"),
]
ILLUM_FILE = [  # fallback: tokens in the file name
    (re.compile(r"(xpl|xn|_xp|cross)", re.I), "XPL"),
    (re.compile(r"(ppl|_pp|plane)", re.I), "PPL"),
    (re.compile(r"(_rl|rl\.|_ref|refl)", re.I), "RL"),
]


def illum_from_desc(desc: str) -> str:
    hits = {lab for pat, lab in ILLUM_DESC if pat.search(desc or "")}
    return hits.pop() if len(hits) == 1 else ("MULTI:" + "+".join(sorted(hits)) if hits else "")


def illum_from_file(name: str) -> str:
    hits = {lab for pat, lab in ILLUM_FILE if pat.search(name or "")}
    return hits.pop() if len(hits) == 1 else ("MULTI:" + "+".join(sorted(hits)) if hits else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = json.load(open(a.metadata))
    samples = d["samples"]
    files_on_disk = {p.name for p in Path(a.images_dir).iterdir() if p.is_file()}
    files_lower = {n.lower(): n for n in files_on_disk}

    rows = []
    for s in samples:
        coarse = str(s.get("class1name") or "").strip()
        fine = str(s.get("classification") or "").strip()
        br = s.get("basic_record") or {}
        pair_basic = str(br.get("PAIR") or "").strip()
        pair_pd = "; ".join(sorted({str(r.get("PAIRING") or "").strip() for r in s.get("petrographic_description_records") or []} - {""}))
        for im in s.get("images", []):
            if im.get("image_category") != "ts":
                continue
            url = im.get("image_url") or ""
            image_id = Path(urlparse(url).path).name if url else im.get("image_file", "")
            desc = im.get("description") or ""
            ill_d = illum_from_desc(desc)
            ill_f = illum_from_file(im.get("image_file", ""))
            rows.append({
                "image_id": image_id,
                "image_file": im.get("image_file", ""),
                "meteorite_id": s.get("sample_id"),
                "sample_number": s.get("sample_number"),
                "coarse_label": coarse,
                "fine_label": fine,
                "year": s.get("year"),
                "pair_field": pair_basic,
                "pairing_field": pair_pd,
                "description": desc,
                "illum_desc": ill_d,
                "illum_file": ill_f,
                "illumination": ill_d or ill_f,
                "illum_source": "description" if ill_d else ("file name" if ill_f else "none"),
                "on_disk": image_id in files_on_disk or image_id.lower() in files_lower,
            })
    listings = pd.DataFrame(rows)
    dup_listings = listings[listings.duplicated("image_id", keep=False)].sort_values("image_id")
    img = listings.drop_duplicates("image_id").reset_index(drop=True)
    labelled = img[(img.coarse_label != "") & (img.fine_label != "")]

    # Same image listed under two meteorites / labels?
    conflict = dup_listings.groupby("image_id").agg(n_met=("meteorite_id", "nunique"), n_fine=("fine_label", "nunique"))
    conflict = conflict[(conflict.n_met > 1) | (conflict.n_fine > 1)]

    fine_counts = labelled.groupby("fine_label").agg(
        coarse_label=("coarse_label", "first"),
        n_coarse_labels=("coarse_label", "nunique"),
        n_images=("image_id", "size"),
        n_meteorites=("meteorite_id", "nunique"),
    ).sort_values("n_images", ascending=False).reset_index()
    fine_counts["in_min50"] = fine_counts["n_images"] >= 50
    fine_counts.to_csv(out / "class_counts.csv", index=False)

    keep = set(fine_counts.loc[fine_counts.in_min50, "fine_label"])
    filt = labelled[labelled.fine_label.isin(keep)]

    ill = labelled["illumination"].value_counts()
    ill_desc_only = labelled["illum_desc"].value_counts()
    unassigned = labelled[~labelled["illumination"].isin(["XPL", "PPL", "RL"])]
    unassigned.to_csv(out / "illumination_unassigned.csv", index=False)

    all_samples_coarse = Counter(str(s.get("class1name") or "").strip() for s in samples)
    ts_met = labelled.drop_duplicates("meteorite_id")

    audit = [
        ("source records (ANSMET samples)", 23175, len(samples), "len(samples) in the metadata snapshot"),
        ("thin-section image listings", 7560, len(listings), "images with image_category == 'ts'"),
        ("distinct thin-section images", "", img.image_id.nunique(), "distinct file names (de-duplicated listings)"),
        ("duplicate listings", "", len(listings) - img.image_id.nunique(), "listings whose file name repeats"),
        ("distinct images present in the image archive", "", int(img.on_disk.sum()), "matched by file name"),
        ("meteorites with thin-section images", 2111, labelled.meteorite_id.nunique(), "distinct sample_id with >= 1 ts image"),
        ("fine types (ts images, labelled)", 173, labelled.fine_label.nunique(), "classification, stripped"),
        ("coarse groups (ts images)", 7, labelled.coarse_label.nunique(), "class1name, stripped"),
        ("coarse groups (all samples)", "", len([k for k in all_samples_coarse if k]), "class1name over all 23,175 records"),
        ("fine types with >= 50 images", 32, len(keep), "rule of the reported Swin split"),
        ("filtered images (types >= 50 images)", 5899, len(filt), ""),
        ("filtered meteorites", 1591, filt.meteorite_id.nunique(), ""),
        ("coarse groups after filtering", 5, filt.coarse_label.nunique(), ""),
        ("XPL images (manuscript 2,869)", 2869, int(ill.get("XPL", 0)), "description field, file name as fallback"),
        ("PPL images (manuscript 2,763)", 2763, int(ill.get("PPL", 0)), "description field, file name as fallback"),
        ("RL images (manuscript 1,911)", 1911, int(ill.get("RL", 0)), "description field, file name as fallback"),
        ("XPL images, description field only", "", int(ill_desc_only.get("XPL", 0)), ""),
        ("PPL images, description field only", "", int(ill_desc_only.get("PPL", 0)), ""),
        ("RL images, description field only", "", int(ill_desc_only.get("RL", 0)), ""),
        ("images with no single illumination", "", len(unassigned), "see illumination_unassigned.csv"),
        ("meteorites with a PAIR entry", "", int((ts_met.pair_field != "").sum()), "basic_record.PAIR"),
        ("meteorites with a PAIRING entry", "", int((ts_met.pairing_field != "").sum()), "petrographic records PAIRING"),
        ("duplicate listings with conflicting meteorite or label", "", len(conflict), ""),
    ]
    aud = pd.DataFrame(audit, columns=["item", "manuscript_value", "found", "rule"])
    aud["match"] = [("" if m == "" else ("yes" if int(m) == int(f) else "NO")) for m, f in zip(aud.manuscript_value, aud.found)]
    aud.to_csv(out / "dataset_audit_counts.csv", index=False)
    img.to_csv(out / "image_table.csv", index=False)
    dup_listings[["image_id", "meteorite_id", "fine_label", "description"]].to_csv(out / "duplicate_listings.csv", index=False)

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(aud.to_string(index=False))
    print("\nillumination (combined):", dict(ill))
    print("illum source:", dict(labelled.illum_source.value_counts()))
    print("\ncoarse groups over ts images:", dict(labelled.coarse_label.value_counts()))
    print("fine types mapped to >1 coarse group:", fine_counts[fine_counts.n_coarse_labels > 1].fine_label.tolist())
    print("\nunassigned illumination examples:")
    print(unassigned[["image_id", "description", "illum_desc", "illum_file"]].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
