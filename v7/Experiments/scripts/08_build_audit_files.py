#!/usr/bin/env python3
"""Assemble the deliverable audit files from the step outputs (run from Revision_v7/).

    python3 -I Experiments/scripts/08_build_audit_files.py

Writes Split_Manifest.csv and Dataset_Audit.csv in Revision_v7/.
"""
from pathlib import Path

import pandas as pd

R = Path(".")
X = R / "Experiments"
P = pd.read_csv(X / "splits/pairing_Split_Manifest.csv", keep_default_na=False)
M = pd.read_csv(X / "splits/meteorite_Split_Manifest.csv", keep_default_na=False)
A50 = pd.read_csv("../rerun_setup/splits/swin_min50.csv", keep_default_na=False)[["image_id", "split"]]
AALL = pd.read_csv("../rerun_setup/splits/swin_all.csv", keep_default_na=False)[["image_id", "split"]]
ANN = pd.read_csv(X / "annotation_masks_final/annotation_summary_final.csv", keep_default_na=False)
H = pd.read_csv(X / "duplicates/image_hashes.csv", keep_default_na=False)[["image_id", "sha256", "phash", "width", "height"]]

man = P.rename(columns={"group_id": "fall_group_id", **{f"split_seed{s}": f"fall_disjoint_seed{s}" for s in range(3)}})
man = man.merge(M[["image_id"] + [f"split_seed{s}" for s in range(3)]].rename(
    columns={f"split_seed{s}": f"meteorite_disjoint_seed{s}" for s in range(3)}), on="image_id", how="left")
man = man.merge(A50.rename(columns={"split": "protocolA_min50_split"}), on="image_id", how="left")
man = man.merge(AALL.rename(columns={"split": "protocolA_all_split"}), on="image_id", how="left")
man = man.merge(ANN[["image_id", "has_sample_id", "fallback_sample_id", "has_scale_bar", "has_scale_value",
                     "mask_fraction_final"]].rename(columns={"has_sample_id": "id_detected_ocr",
                                                             "fallback_sample_id": "id_box_from_template",
                                                             "has_scale_bar": "scale_bar_detected",
                                                             "has_scale_value": "scale_value_detected",
                                                             "mask_fraction_final": "annotation_mask_fraction"}),
                on="image_id", how="left")
man = man.merge(H, on="image_id", how="left")
man["annotation_mask_file"] = "Experiments/annotation_masks_final/masks/" + man.image_id.str.rsplit(".", n=1).str[0] + ".png"
for c in ("protocolA_min50_split", "protocolA_all_split"):
    man[c] = man[c].fillna("not in split")
man.to_csv(R / "Split_Manifest.csv", index=False)

rows = []
cnt = pd.read_csv(X / "audit/dataset_audit_counts.csv", keep_default_na=False)
for r in cnt.itertuples(index=False):
    status = {"yes": "matches", "NO": "DIFFERS"}.get(r.match, "information")
    rows.append(("dataset counts", r.item, r.manuscript_value, r.found, status, r.rule))
notes = {
    "meteorites with thin-section images": "2,111 records carry a thin-section listing; after removing duplicate listings, "
        "LAP 04840 keeps no image of its own (its 3 files are also listed under LAP 03840), so 2,110 meteorites remain.",
    "XPL images (manuscript 2,869)": "The manuscript's 2,869/2,763/1,911 are counts over the 7,560 listings (duplicates included); "
        "over the 7,555 distinct files they are 2,868/2,760/1,910.",
    "images with no single illumination": "The 17 'missing' images are verified from the metadata: 16 NASA photographs of "
        "ALH 81005 (S83-xxxxx files) whose description gives no illumination, and 1 file (GRO06050slice.JPG) that ANSMET "
        "describes as a photograph of a slice, not a thin section.",
}
rows = [(s, i, m, f, st, (notes.get(i, "") or n)) for s, i, m, f, st, n in rows]
dl = pd.read_csv(X / "audit/duplicate_listings.csv", keep_default_na=False)
rows.append(("duplicates", "duplicate listings (same file name listed twice)", "", len(dl) // 2 if len(dl) else 0,
             "information", "; ".join(sorted(set(dl.image_id)))))
V = pd.read_csv(X / "duplicates/duplicate_pairs_verified.csv")
rows += [
    ("duplicates", "exact byte-identical image pairs", "", int((V.kind == "exact").sum()), "information",
     "all within one meteorite"),
    ("duplicates", "hash candidate pairs checked geometrically", "", int((V.kind != "exact").sum()), "information",
     "SIFT + RANSAC with annotation regions excluded"),
    ("duplicates", "same field of view, same meteorite", "", int((V.same_field_of_view & V.same_meteorite).sum()), "information", ""),
    ("duplicates", "same field of view, different meteorites", "", int((V.same_field_of_view & ~V.same_meteorite).sum()),
     "FLAG", "PRE 95401 (L3.4) / PRE 95411 (R3): two images each show the other meteorite's section (probable file swap; "
     "4 images excluded from Protocol B); LAP 02302 / LAP 03785: match on residual label pixels (grouped, harmless)"),
]
for g in ("pairing", "meteorite"):
    a = pd.read_csv(X / f"splits/{g}_split_audit.csv")
    for r in a.itertuples(index=False):
        st = "PASS" if ("overlap" in r.check or "across partitions" in r.check) and r.value == 0 else (
            "FAIL" if ("overlap" in r.check or "across partitions" in r.check) else "information")
        rows.append((f"split ({'fall-disjoint' if g == 'pairing' else 'meteorite-disjoint'})", f"{r.scope}: {r.check}", "", r.value, st, ""))
for name, path in (("Protocol A swin_min50", "../rerun_setup/splits/swin_min50.csv"), ("Protocol A swin_all", "../rerun_setup/splits/swin_all.csv"),
                   ("Protocol A vlm_8020", "../rerun_setup/splits/vlm_8020.csv")):
    s = pd.read_csv(path, keep_default_na=False)[["image_id", "split"]].drop_duplicates("image_id").merge(
        P[["image_id", "meteorite_id", "group_id"]], on="image_id", how="left")
    tr, te = s[s.split == "train"], s[s.split == "test"]
    rows.append(("leakage, original splits", f"{name}: test images whose meteorite is in training", "", round(te.meteorite_id.isin(set(tr.meteorite_id)).mean(), 4), "FLAG", f"{len(te)} test images"))
    rows.append(("leakage, original splits", f"{name}: test images whose fall (pairing group) is in training", "", round(te.group_id.isin(set(tr.group_id)).mean(), 4), "FLAG", ""))
sc = pd.read_csv(X / "shortcut_metadata.csv")
for r in sc.itertuples(index=False):
    rows.append(("metadata-only shortcut", f"{r.protocol} {r.level} {r.features}", "", f"acc {r.accuracy:.3f} / macro-F1 {r.macro_f1:.3f}", "information", f"n_test {r.n_test}"))
ann = ANN
rows += [
    ("annotation masks", "images with the meteorite number confirmed by OCR", "", round(ann.has_sample_id.astype(str).eq("True").mean(), 4), "information", ""),
    ("annotation masks", "images with a meteorite-number box from a batch template", "", round(ann.fallback_sample_id.astype(str).eq("True").mean(), 4), "information", ""),
    ("annotation masks", "images with a scale bar or value masked", "", round(ann.scale_masked.astype(str).eq("True").mean(), 4), "information", ""),
    ("annotation masks", "mean masked area fraction", "", round(ann.mask_fraction_final.mean(), 4), "information", "median " + str(round(ann.mask_fraction_final.median(), 4))),
]
D = pd.DataFrame(rows, columns=["section", "item", "manuscript_value", "found", "status", "note"])
D.to_csv(R / "Dataset_Audit.csv", index=False)
print(f"Split_Manifest.csv: {len(man)} rows, {man.shape[1]} columns; Dataset_Audit.csv: {len(D)} rows")
print(D.status.value_counts().to_string())
