#!/usr/bin/env python3
"""v9 brief, item 13: dataset consistency audit, flow table and recorded-fall manifest. CPU only; reads, never changes, the v7 files.

Inputs: the metadata snapshot (antarctic_full_dataset.json, 10 March 2026), the v7 audit tables (v7/Experiments/audit/,
duplicates/), v7/Dataset_Audit.csv and v7/Split_Manifest.csv.
Outputs (v9/Dataset_Audit/):
  Dataset_Consistency_Audit.csv   every count with its definition, source and the value stated in manuscript v8
  Dataset_Flow.csv                from the 23,175 records to the observations of each experimental protocol
  Recorded_Fall_Manifest.csv      one row per recorded fall (catalog-defined pairing group)
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]; PROJ = V9.parent; V7 = PROJ / "v7"; OUT = V9 / "Dataset_Audit"; OUT.mkdir(exist_ok=True)
META = PROJ / "drive_data/Antarctic_Meteorites/Data/antarctic_full_dataset.json"
M = pd.read_csv(V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False); A7 = pd.read_csv(V7 / "Dataset_Audit.csv", dtype=str, keep_default_na=False)
DL = pd.read_csv(V7 / "Experiments/audit/duplicate_listings.csv", dtype=str, keep_default_na=False); IT = pd.read_csv(V7 / "Experiments/audit/image_table.csv", dtype=str, keep_default_na=False)
a7 = lambda item: A7[A7.item == item].iloc[0].found
js = json.load(open(META)); S = js["samples"]
ts = [(s["sample_number"], im) for s in S for im in (s.get("images") or []) if im.get("image_category") == "ts"]
m50 = M[M.subset == "min50"]; ex = M[M.excluded_reason != ""]; ex50 = ex[ex.subset == "min50"]
dup_names = DL.image_id.unique(); dup_conflict = DL.groupby("image_id").apply(lambda g: g.meteorite_id.nunique() > 1 or g.fine_label.nunique() > 1, include_groups=False)
rows = []


def add(cat, item, value, definition, source, v8=""):
    rows.append({"category": cat, "item": item, "value": value, "definition": definition, "source": source, "manuscript_v8": v8,
                 "status": "" if v8 == "" else ("matches" if str(v8).replace(",", "") == str(value).replace(",", "") else "differs")})


add("source", "metadata records", len(S), "sample records in the NASA Antarctic Meteorite Classification Database snapshot", f"{META.name}, generated {js.get('meta', {}).get('generated', js.get('meta', {}).get('date', '2026-03-10'))}", "23,175")
add("listings", "thin-section image listings", len(ts), "image entries with image_category == 'ts' (one file can be listed more than once)", "metadata", "7,560")
add("listings", "duplicate listings", len(dup_names), "file names listed twice (5 files, 10 listings)", "audit/duplicate_listings.csv", "5")
add("listings", "duplicate listings under two different meteorites", int(dup_conflict.sum()), "LAP004840_37 PPL, REF and XN files, listed under LAP 03840 (LL6) and LAP 04840 (R6)", "audit/duplicate_listings.csv")
add("listings", "duplicate listings within one meteorite", int((~dup_conflict).sum()), "BTN 00300 and SAN 03489: the same file listed twice for the same meteorite", "audit/duplicate_listings.csv")
add("files", "distinct image files", M.image_id.nunique(), "distinct file names after de-duplicating listings; all present in the image archive", "Split_Manifest.csv", "7,555")
add("files", "meteorites with an image file", M.meteorite_id.nunique(), "after de-duplication; LAP 04840 has no file of its own (its three files are kept under LAP 03840)", "Split_Manifest.csv", "2,110")
n_rec_ts = len({sn for sn, _ in ts}); add("files", "records carrying a thin-section listing", n_rec_ts, "records with at least one 'ts' listing, before de-duplication (LAP 04840 has only the three files also listed under LAP 03840)", "metadata", "2,111")
add("files", "photographs of a slice (not a thin section)", int((M.excluded_reason.str.startswith("not a thin section")).sum()), "GRO 06050 slice photograph listed as 'ts' in the database", "Split_Manifest.csv", "1")
add("files", "thin-section images", M.image_id.nunique() - int((M.excluded_reason.str.startswith("not a thin section")).sum()), "distinct files minus the slice photograph", "Split_Manifest.csv")
for l in ("XPL", "PPL", "RL"): add("illumination", f"{l} files", int((M.illumination == l).sum()), "distinct files; description field, file name as fallback; v8 counted listings (7,560), these are distinct files (7,555)", "Split_Manifest.csv")
add("illumination", "files without one illumination", int((M.illumination == "").sum()), "16 NASA photographs of ALH 81005 (S83-xxxxx) without illumination, and the GRO 06050 slice photograph", "Split_Manifest.csv", "17")
add("duplicates", "byte-identical file pairs", int(a7("exact byte-identical image pairs")), "different file names, identical bytes (SHA-256); all within one meteorite; kept, since a meteorite never crosses a partition", "duplicates/image_hashes.csv")
add("duplicates", "near-duplicate pairs, same field of view, same meteorite", int(a7("same field of view, same meteorite")), "perceptual-hash candidates confirmed by SIFT + RANSAC; kept, within one meteorite", "duplicates/duplicate_pairs_verified.csv")
add("duplicates", "near-duplicate pairs, same field of view, different meteorites", int(a7("same field of view, different meteorites")), "PRE 95401 (L3.4) and PRE 95411 (R3): two images of each show the other meteorite's field (probably exchanged files)", "duplicates/duplicate_pairs_verified.csv")
add("exclusions", "images excluded from the new splits", len(ex), "slice photograph (1) + LAP004840_37 files (3) + PRE 95401/95411 exchanged files (4)", "Split_Manifest.csv", "8")
add("exclusions", "contradictory specimen assignments", len(ex) - 1, "3 LAP004840_37 files (listed under two meteorites of different types) + 4 PRE files (field of view of the other meteorite)", "Split_Manifest.csv", "7")
add("exclusions", "excluded images among the 32 types", len(ex50), "3 LAP004840_37 files (LL6) + 2 PRE 95401 files (L3.4)", "Split_Manifest.csv", "5")
add("taxonomy", "fine types (all files)", M.fine_label.nunique(), "classification string, surrounding spaces removed", "Split_Manifest.csv", "173")
add("taxonomy", "broad groups (all files)", M.coarse_label.nunique(), "group field of the database", "Split_Manifest.csv", "7")
add("benchmark", "types with at least 50 images", m50.fine_label.nunique(), "rule of the original Swin split; counted before exclusions", "Split_Manifest.csv", "32")
add("benchmark", "benchmark images (32 types)", len(m50), "files of the 32 types, before exclusions", "Split_Manifest.csv", "5,899")
add("benchmark", "benchmark meteorites", m50.meteorite_id.nunique(), "", "Split_Manifest.csv", "1,591")
add("benchmark", "benchmark broad groups", m50.coarse_label.nunique(), "", "Split_Manifest.csv", "5")
add("benchmark", "recorded falls of the benchmark", m50.fall_group_id.nunique(), "catalog-defined pairing groups: connected components of PAIR/PAIRING links over all 23,175 records, or single unpaired stones", "Split_Manifest.csv", "767")
add("benchmark", "recorded falls with more than one meteorite", int((m50.groupby("fall_group_id").meteorite_id.nunique() > 1).sum()), "", "Split_Manifest.csv")
add("benchmark", "benchmark images in the new splits", len(m50) - len(ex50), "after the 5 exclusions", "Split_Manifest.csv", "5,894")
pd.DataFrame(rows).to_csv(OUT / "Dataset_Consistency_Audit.csv", index=False)

flow = [("NASA database records (snapshot 10 Mar 2026)", len(S), "", ""), ("records with a thin-section ('ts') listing", n_rec_ts, "", ""), ("thin-section listings", len(ts), "", ""),
        ("distinct image files (5 listings duplicated)", M.image_id.nunique(), M.meteorite_id.nunique(), M.fall_group_id.nunique()),
        ("thin-section images (minus 1 slice photograph)", M.image_id.nunique() - 1, "", ""),
        ("files of the 32 types with >= 50 images", len(m50), m50.meteorite_id.nunique(), m50.fall_group_id.nunique()),
        ("benchmark files in the new splits (5 contradictory assignments excluded)", len(m50) - len(ex50), m50[m50.excluded_reason == ""].meteorite_id.nunique(), m50[m50.excluded_reason == ""].fall_group_id.nunique())]
F = pd.DataFrame(flow, columns=["step", "images", "meteorites", "recorded_falls"])
prot = []
for name, col in (("image-level split (v6 Protocol A, 32 types)", "protocolA_min50_split"), *[(f"meteorite-disjoint split {s+1}", f"meteorite_disjoint_seed{s}") for s in range(3)], *[(f"fall-disjoint split {s+1}", f"fall_disjoint_seed{s}") for s in range(3)]):
    for part in ("train", "val", "test"):
        q = m50[m50[col] == part]; prot.append({"step": f"{name}: {part}", "images": len(q), "meteorites": q.meteorite_id.nunique(), "recorded_falls": q.fall_group_id.nunique()})
pall = []
for s in range(3):
    c = f"fall_disjoint_seed{s}"; q = M[(M[c] == "train")]; pall.append({"step": f"fall-disjoint split {s+1}, all types: train (VLM training set)", "images": len(q), "meteorites": q.meteorite_id.nunique(), "recorded_falls": q.fall_group_id.nunique()})
pd.concat([F, pd.DataFrame(prot), pd.DataFrame(pall)], ignore_index=True).to_csv(OUT / "Dataset_Flow.csv", index=False)

g = M.groupby("fall_group_id"); R = pd.DataFrame({"meteorites": g.meteorite_id.nunique(), "images": g.size(), "images_32_types": g.apply(lambda x: (x.subset == "min50").sum(), include_groups=False),
                                                  "fine_types": g.fine_label.agg(lambda s: "; ".join(sorted(set(s)))), "broad_groups": g.coarse_label.agg(lambda s: "; ".join(sorted(set(s)))),
                                                  "n_fine_types": g.fine_label.nunique(), "members": g.meteorite_id.agg(lambda s: " ".join(sorted(set(s))))})
R["in_benchmark"] = R.images_32_types > 0; R["share_of_type_images"] = ""
for f, r in R[R.in_benchmark].iterrows():
    t = m50[m50.fall_group_id == f].fine_label.value_counts(); R.loc[f, "share_of_type_images"] = "; ".join(f"{k}: {v / (m50.fine_label == k).sum():.3f}" for k, v in t.items())
R.reset_index().rename(columns={"fall_group_id": "recorded_fall_id"}).to_csv(OUT / "Recorded_Fall_Manifest.csv", index=False)
print(pd.DataFrame(rows)[["item", "value", "manuscript_v8", "status"]].to_string(index=False)); print(F.to_string(index=False))
print("recorded falls:", len(R), "| in benchmark:", int(R.in_benchmark.sum()), "| with > 1 fine type:", int((R.n_fine_types > 1).sum()))
