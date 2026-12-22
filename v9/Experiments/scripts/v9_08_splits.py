#!/usr/bin/env python3
"""v9 splits for the GPU batch (V9_Protocol.md). CPU only, deterministic (fixed seeds). Every file has the v7 split format
(image_id, image_file, sample_number, coarse_label, fine_label, split, subset, meteorite_id, group_id, illumination); rows not used
by a design are left out. Inputs: v7/Experiments/splits/{pairing,meteorite}_min50_seed{0,1,2}.csv (5,894 benchmark images,
group_id = recorded fall). Outputs: v9/Experiments/splits_v9/ and Learning_Curves/Training_Fall_Subsets/.

1 Controlled exposure (brief 6.3). One common test set and validation set; three training conditions:
    C1 includes other images of the test meteorite; C2 excludes the test meteorite but includes other meteorites of its recorded fall;
    C3 excludes the whole recorded fall. Validation = the validation falls of fall-disjoint split 1 (never trained on, never tested).
    Test falls: every recorded fall outside that validation set with >= 2 meteorites, one of which has >= 2 images; per fall one such
    meteorite m* is drawn (seed 9001) and floor(n/2) of its images (drawn) form the test set; its other images are C1's same-meteorite
    material. Training size and type mix are matched exactly: per type, every condition gets N_t = min over conditions of the available
    images; the exposure material (same meteorite in C1, same fall in C1 and C2) is kept first, the rest is filled with images of
    other falls in one shared random order. Test meteorites of a type with N_t = 0 are dropped (none expected).
2 Grouped 5-fold cross-validation over recorded falls (internal robustness, not independent confirmation): falls are assigned,
    largest first, to the fold with the fewest images of the fall's main type (ties: fewest images, then seed 9002); fold k is the
    test set, fold k+1 (mod 5) the validation set, the other three folds train. Every fall is tested exactly once.
3 Learning curves (brief 9): for fall-disjoint split s, the training falls of each type (by its main type) are put in a random order
    (seed 1000*s + draw); fraction f keeps the first max(1, round(f * n)) falls of every type, so subsets are nested within a draw and
    every type keeps at least one fall. Fractions 0.10, 0.25, 0.50, 0.75 (1.00 = the full training set). Draws: 3 on split 1, 1 on splits 2-3.
    Validation and test sets are those of the split.
4 Sample diversity at a matched image budget (brief 9.3), split 1, three draws (seed 2000 + draw). Per type, A = fewer falls with all
    their images: whole falls in random order, skipping a fall that would take the type above half its training images once at least
    one fall is in; B = exactly the same number of images of the type, taken one per fall in turn (random order), so that they come
    from as many falls as possible. Image budgets and type mix of A and B are identical; only the number of falls differs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; V9 = HERE.parents[1]; PROJ = V9.parent; SPL7 = PROJ / "v7/Experiments/splits"
OUT = V9 / "Experiments/splits_v9"; LCD = V9 / "Learning_Curves/Training_Fall_Subsets"; OUT.mkdir(parents=True, exist_ok=True); LCD.mkdir(parents=True, exist_ok=True)
S = [pd.read_csv(SPL7 / f"pairing_min50_seed{s}.csv", dtype=str, keep_default_na=False) for s in range(3)]; BASE = S[0].drop(columns="split")
COLS = list(S[0].columns); report = {}
main_type = BASE.groupby("group_id").fine_label.agg(lambda s: s.value_counts().index[0])


def write(name, df):
    df = df[COLS].reset_index(drop=True); assert df.split.isin(["train", "val", "test"]).all()
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (set(df[df.split == a].group_id) & set(df[df.split == b].group_id)) or name.startswith("exposure_C1") or name.startswith("exposure_C2"), (name, a, b)
        assert not (set(df[df.split == a].image_id) & set(df[df.split == b].image_id)), (name, a, b)
    df.to_csv(OUT / f"{name}.csv", index=False); return df


# ---------------------------------------------------------------- 1 controlled exposure
rng = np.random.default_rng(9001); s0 = S[0]; val_falls = set(s0[s0.split == "val"].group_id)
pool = BASE[~BASE.group_id.isin(val_falls)]; met_n = pool.groupby("meteorite_id").size(); fall_mets = pool.groupby("group_id").meteorite_id.nunique()
test_rows, same_met, same_fall = [], [], []
for f in sorted(fall_mets[fall_mets >= 2].index):
    cand = sorted(m for m in pool[pool.group_id == f].meteorite_id.unique() if met_n[m] >= 2)
    if not cand: continue
    m = cand[rng.integers(len(cand))]; imgs = pool[pool.meteorite_id == m].image_id.tolist(); rng.shuffle(imgs); k = len(imgs) // 2
    test_rows += imgs[:k]; same_met += imgs[k:]; same_fall += pool[(pool.group_id == f) & (pool.meteorite_id != m)].image_id.tolist()
test_falls = set(BASE[BASE.image_id.isin(test_rows)].group_id); other = pool[~pool.group_id.isin(test_falls)].image_id.tolist()
order = {i: r for r, i in enumerate(np.random.default_rng(9003).permutation(sorted(other)))}
avail = {"C1": same_met + same_fall + other, "C2": same_fall + other, "C3": other}; typ = BASE.set_index("image_id").fine_label
N = {t: min(sum(typ[i] == t for i in avail[c]) for c in avail) for t in sorted(BASE.fine_label.unique())}
cond_train = {}
for c, ids in avail.items():
    keep = []
    for t, n in N.items():
        expo = [i for i in (same_met + same_fall if c == "C1" else (same_fall if c == "C2" else [])) if typ[i] == t]; rest = sorted((i for i in other if typ[i] == t), key=order.get)
        keep += (expo + rest)[:n]
    cond_train[c] = set(keep)
dropped = [i for i in test_rows if N[typ[i]] == 0]; test_ids = [i for i in test_rows if N[typ[i]] > 0]
for c in avail:
    d = BASE[BASE.image_id.isin(cond_train[c] | set(test_ids) | set(s0[s0.split == "val"].image_id))].copy()
    d["split"] = np.where(d.image_id.isin(test_ids), "test", np.where(d.image_id.isin(val_falls and set(s0[s0.split == "val"].image_id)), "val", "train"))
    write(f"exposure_{c}", d)
comp = pd.DataFrame({c: pd.Series([typ[i] for i in cond_train[c]]).value_counts() for c in avail}).fillna(0).astype(int)
assert (comp.C1 == comp.C2).all() and (comp.C2 == comp.C3).all()
tm = BASE[BASE.image_id.isin(test_ids)]
report["exposure"] = {"test_falls": len(test_falls), "test_meteorites": int(tm.meteorite_id.nunique()), "test_images": len(test_ids), "test_images_dropped_type_absent": len(dropped),
                      "training_images_per_condition": int(comp.C1.sum()), "types_in_training": int((comp.C1 > 0).sum()),
                      "C1_same_meteorite_images_kept": int(len(cond_train["C1"] & set(same_met))), "C1_same_fall_images_kept": int(len(cond_train["C1"] & set(same_fall))), "C2_same_fall_images_kept": int(len(cond_train["C2"] & set(same_fall))),
                      "test_types": int(tm.fine_label.nunique()), "test_meteorites_per_type": tm.groupby("fine_label").meteorite_id.nunique().to_dict()}

# ---------------------------------------------------------------- 2 grouped 5-fold cross-validation
rng = np.random.default_rng(9002); fs = BASE.groupby("group_id").size().sort_values(ascending=False); load = np.zeros((5, 0)).tolist(); typeload = {}; tot = np.zeros(5); fold = {}
tie = {f: rng.random() for f in fs.index}
for f in sorted(fs.index, key=lambda f: (-fs[f], tie[f])):
    t = main_type[f]; tl = typeload.setdefault(t, np.zeros(5)); k = min(range(5), key=lambda j: (tl[j], tot[j], j)); fold[f] = k; tl[k] += fs[f]; tot[k] += fs[f]
for k in range(5):
    d = BASE.copy(); fk = d.group_id.map(fold); d["split"] = np.where(fk == k, "test", np.where(fk == (k + 1) % 5, "val", "train")); write(f"cv5_fold{k}", d)
report["cv5"] = {"images_per_fold": [int(tot[k]) for k in range(5)], "falls_per_fold": pd.Series(fold).value_counts().sort_index().tolist(), "every_fall_tested_once": True}

# ---------------------------------------------------------------- 3 learning curves
FR = (0.10, 0.25, 0.50, 0.75); lc = []
for s in range(3):
    tr = S[s][S[s].split == "train"]; mt = tr.groupby("group_id").fine_label.agg(lambda x: x.value_counts().index[0])
    for d in (range(3) if s == 0 else range(1)):
        rng = np.random.default_rng(1000 * s + d); ordered = {t: list(rng.permutation(sorted(mt[mt == t].index))) for t in sorted(mt.unique())}; prev = set()
        for f in FR:
            keep = {g for t, gs in ordered.items() for g in gs[:max(1, int(round(f * len(gs))))]}; assert prev <= keep; prev = keep
            df = S[s][(S[s].split != "train") | S[s].group_id.isin(keep)]; write(f"lc_s{s+1}_d{d}_f{int(f*100):03d}", df)
            sub = tr[tr.group_id.isin(keep)]; missing = sorted(set(tr.fine_label) - set(sub.fine_label))
            lc.append({"split": s + 1, "draw": d, "fraction": f, "training_falls": len(keep), "training_falls_all": tr.group_id.nunique(), "training_images": len(sub), "training_images_all": len(tr),
                       "types_represented": sub.fine_label.nunique(), "types_missing": "; ".join(missing)})
            pd.Series(sorted(keep), name="recorded_fall_id").to_csv(LCD / f"lc_s{s+1}_d{d}_f{int(f*100):03d}_falls.csv", index=False)
pd.DataFrame(lc).to_csv(LCD / "Training_Fall_Subsets_Summary.csv", index=False); report["learning_curves"] = pd.DataFrame(lc).groupby("fraction")[["training_falls", "training_images", "types_represented"]].mean().round(1).to_dict()

# ---------------------------------------------------------------- 4 sample diversity at a matched image budget
tr = S[0][S[0].split == "train"]; div = []
for d in range(3):
    rng = np.random.default_rng(2000 + d); keepA, keepB = set(), set()
    for t, g in tr.groupby("fine_label"):
        target = len(g) / 2; falls = list(rng.permutation(sorted(g.group_id.unique()))); A_t = []
        for f in falls:                                   # A: whole falls in random order; a fall that would overshoot the half is skipped once any fall is in
            ids = g[g.group_id == f].image_id.tolist()
            if A_t and len(A_t) + len(ids) > target: continue
            A_t += ids
            if len(A_t) >= target: break
        keepA |= set(A_t); bud = len(A_t)
        per = {f: list(rng.permutation(sorted(gf.image_id))) for f, gf in g.groupby("group_id")}; order_f = list(rng.permutation(sorted(per))); B_t = []; r = 0
        while len(B_t) < bud:                             # B: the same number of images, one image per fall in turn, so as many falls as possible
            for f in order_f:
                if len(B_t) >= bud: break
                if r < len(per[f]): B_t.append(per[f][r])
            r += 1
        keepB |= set(B_t); assert len(B_t) == bud
    for name, keep in (("A_fewer_falls", keepA), ("B_more_falls", keepB)):
        df = S[0][(S[0].split != "train") | S[0].image_id.isin(keep)]; write(f"div_{name}_d{d}", df); sub = tr[tr.image_id.isin(keep)]
        div.append({"strategy": name, "draw": d, "training_images": len(sub), "training_falls": sub.group_id.nunique(), "types": sub.fine_label.nunique()})
report["diversity"] = div
json.dump(report, open(OUT / "v9_splits_report.json", "w"), indent=1, default=int); print(json.dumps(report, indent=1, default=int)[:3000])
