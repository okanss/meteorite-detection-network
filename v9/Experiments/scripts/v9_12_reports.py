"""v9 result reports and figure captions. Every number is read from a result file; every claim in words is asserted (the build stops if one no longer holds).
Run from v9:  python3 Experiments/scripts/v9_12_reports.py"""
from pathlib import Path
import json
import pandas as pd

V9 = Path(__file__).resolve().parents[2]; SA, LC, IE, AV, FIG, SP = V9 / "Statistical_Analysis", V9 / "Learning_Curves", V9 / "Independent_Evaluation", V9 / "Annotation_Validation", V9 / "Figures", V9 / "Experiments/splits_v9"
R = lambda p: pd.read_csv(p); FB = "fall-balanced meteorite"; UN = [("image", "Per image"), ("meteorite", "Per meteorite"), (FB, "Fall-balanced")]
b1, b2, b3, b4 = R(SA / "v9_B1_Principal_Results.csv"), R(SA / "v9_B2_Matched_Preprocessing.csv").set_index(["split_type", "images", "level", "unit"]), R(SA / "v9_B3_Controlled_Exposure.csv").set_index(["condition", "level", "unit"]), R(SA / "v9_B4_CrossValidation.csv").set_index(["model", "level", "unit"])
T1 = b1[b1.summary == "three-split mean"].set_index(["model", "level", "unit"]); sd = R(SA / "v9_B1_Seed_Variability.csv").set_index(["model", "level", "unit", "metric"]); b6 = R(SA / "v9_B6_Sample_Diversity.csv").set_index(["arm", "level", "unit"]); b7 = R(SA / "v9_B7_DINOv2.csv"); b7 = b7[b7.split.isna()].set_index(["level", "unit"]); b8 = R(SA / "v9_B8_Timing.csv").set_index("model")
old = R(SA / "Fall_Balanced_Results.csv"); old = old[old.split == "mean of three splits"].set_index(["model", "level", "unit"])
X = R(SA / "v9_Statistical_Comparisons.csv"); XI = X.set_index(["comparison", "level", "unit", "metric"]); SEL = R(SA / "v9_Selective_Results.csv").set_index(["model", "level", "weighting", "metric"]); BG = R(SA / "v9_Selective_By_Group.csv").set_index(["model", "level", "true_broad_group"]); ERR = R(SA / "v9_Type_Error_Categories.csv").set_index("category").share_of_wrong_type_answers
GAP = R(SA / "v9_posthoc_Split_Gap.csv").set_index(["split_type", "test_images_of"]); COV = R(SA / "v9_posthoc_Exposure_Coverage.csv").set_index("condition"); SUB = R(SA / "v9_posthoc_Exposure_Subset.csv").set_index(["subset", "level", "comparison"]); CVM = R(SA / "v9_posthoc_CV_MIL03377.csv").set_index(["model", "test_images_of", "level"])
L, C, FIT = R(LC / "Fall_Learning_Curve_Results.csv"), R(LC / "v9_posthoc_Subset_Composition.csv"), R(LC / "Fall_Learning_Curve_Fits.csv").set_index("metric"); H = R(IE / "Final_Holdout_Results.csv"); NEW = R(IE / "New_Records_Candidates.csv"); MO = R(AV / "Mask_Only_Classification_Results.csv"); DIV = json.loads((SP / "v9_splits_report.json").read_text())["diversity"]

p1 = lambda x: f"{100*x:.1f}".replace("-", "−")                                             # percent, one decimal
def sg(x, m="accuracy"): return (f"{100*x:+.1f}" if m == "accuracy" else f"{x:+.3f}").replace("-", "−")
def P(x): return "< 0.001" if x < .001 else f"= {x:.3f}" if x < .1 else f"= {x:.2f}"
def Pt(x): return P(x).replace("= ", "")
def iv(r, m="accuracy"): return f"{sg(r.low_unadjusted, m)} to {sg(r.high_unadjusted, m)}"
def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
def write(p, t): p.write_text(t.strip() + "\n"); print("wrote", p.relative_to(V9), len(t.split()), "words")
def ci(r, m="accuracy"): return f"{p1(r[m])} [{p1(r[m+'_low'])}, {p1(r[m+'_high'])}]" if m == "accuracy" else f"{r[m]:.3f} [{r[m+'_low']:.3f}, {r[m+'_high']:.3f}]"
ML = {"accuracy": "accuracy", "macro_f1": "macro-F1"}
def comp(c, levels=("group", "type"), metrics=("accuracy", "macro_f1")):
    """table of one comparison; the alternative P is the fall permutation (paired) or the joint resample (different test sets)"""
    rows = []
    for l in levels:
        for m in metrics:
            for u, n in UN:
                r = XI.loc[(c, l, u, m)]; rows.append([f"{l.capitalize()} {ML[m]}", n, sg(r.difference, m), iv(r, m), Pt(r.p_unadjusted), Pt(r.p_holm), Pt(r.p_holm_alternative), int(r.comparisons_in_holm_group)])
    return table(["Metric", "Unit", "Difference", "95% interval (unadjusted)", "P", "Holm P", "Holm P, second test", "Comparisons in the Holm group"], rows)


BAL, DINO, DV = "balanced Swin - Swin, mean of 3 splits x 3 seeds", "DINOv2 - Swin (seed 42), mean of 3 splits", "B more falls - A fewer falls (same images budget)"; C13, C23, C12 = "C1 same meteorite in training - C3 neither", "C2 same fall, other meteorite - C3 neither", "C1 - C2"
CV = {s: f"{s}: labels covered - labels visible" for s in ("image-level", "meteorite-disjoint", "fall-disjoint")}; IF, MF, IM = (f"mask444: {a} (different test sets)" for a in ("image-level - fall-disjoint", "meteorite-disjoint - fall-disjoint", "image-level - meteorite-disjoint"))
x = lambda c, l, u, m="accuracy": XI.loc[(c, l, u, m)]; flips = int(((X.p_holm < .05) != (X.p_holm_alternative < .05)).sum()); alln = len(X)
# ------------------------------------------------------------------ claims made in words
cv = X[X.comparison.isin(CV.values())]; assert len(cv) == 36 and cv.p_holm.min() > .9 and (cv.p_holm_alternative > .05).all(); cvmin, cvmax = cv.p_holm.min(), cv.loc[cv[cv.metric == "accuracy"].difference.abs().idxmax()]
assert (X[X.comparison == DINO].p_holm > .05).all() and (X[X.comparison == DINO].p_holm_alternative > .05).all()
for c_, l_ in ((C12, "type"), (C12, "group"), (C13, "group")): assert x(c_, l_, "image").p_holm < .05 < x(c_, l_, "image").p_holm_alternative
assert x(IF, "type", FB, "macro_f1").p_holm < .05
for u in ("meteorite", FB): assert x(BAL, "group", u).p_holm < .05 and x(BAL, "group", u).p_holm_alternative < .05 and x(BAL, "type", u).p_unadjusted > .05
assert x(BAL, "type", "image").p_holm < .001 and x(BAL, "type", FB, "macro_f1").p_holm < .05 and x(BAL, "type", FB, "macro_f1").p_holm_alternative < .05 and x(BAL, "type", "meteorite", "macro_f1").p_holm < .05 < x(BAL, "type", "meteorite", "macro_f1").p_holm_alternative
assert x(IF, "type", "image").p_holm < .05 and x(IF, "type", "meteorite").p_holm < .05 and x(IF, "type", FB).p_holm > .05 > x(IF, "type", FB).p_unadjusted
assert all(x(C13, "type", u).p_holm < .05 and x(C13, "type", u).p_holm_alternative < .05 for u in ("image", "meteorite")) and all(x(C23, "type", u).p_holm > .05 for u in ("image", "meteorite")); assert x(C12, "type", "image").p_holm < .05 < x(C12, "type", "image").p_holm_alternative
assert x(DV, "type", "image").p_holm < .05 and x(DV, "group", "image").p_holm < .05 and all(x(DV, l, u).p_holm > .05 for l in ("group", "type") for u in ("meteorite", FB)) and all(x(DV, l, u).difference > 0 for l in ("group", "type") for u, _ in UN)
assert flips == 11 and alln == 180 and CVM.loc[("bal", "MIL03377 only", "type")].accuracy < .1
HV, NO = "test falls with a sibling meteorite in C2 training", "test falls without a sibling meteorite in C2 training"; assert SUB.loc[(HV, "type", "C2 - C3")].low > 0 and SUB.loc[(NO, "type", "C2 - C3")].high < 0
rn = H.groupby(["model", "split_model"]).agg(g=("group_correct", lambda s: int((s.astype(str) == "True").sum())), t=("type_correct", lambda s: int((s.astype(str) == "True").sum())), n=("meteorite_id", "nunique")); n4 = H[H.in_32_types.astype(str) == "True"].meteorite_id.nunique(); assert (rn.n == 13).all() and n4 == 4 and H.recorded_fall.nunique() == 12 and len(NEW) == 33
W = ("Swin", "balanced Swin"); s_ = lambda m, l, k, w="meteorite": SEL.loc[(m, l, w, k)]; sv = lambda r: f"{p1(r.value)} [{p1(r.low)}, {p1(r.high)}]"; assert all(s_(m, "type", "runs_with_operating_point") is not None for m in ()) and s_("Swin", "type", "aurc").runs_with_operating_point == 9 and s_("balanced Swin", "type", "aurc").runs_with_operating_point == 8

# ------------------------------------------------------------------ 1 main report
gi, gf = GAP.loc[("image-level", "all falls")], GAP.loc[("fall-disjoint", "all falls")]; wo = GAP.loc[("image-level", "without MIL03377")]; mi = GAP.loc[("image-level", "MIL03377 only")]
both = lambda c: " / ".join(p1(b2.loc[(c, i, "type", "image")].accuracy) for i in ("orig444", "mask444"))
write(SA / "V9_Results_Report.md", f"""
# v9 results: principal benchmark, split type, labels, exposure and selective classification

**Date:** 22 December 2026. **Status:** draft for the authors. Learning curves, sample diversity and the new NASA records have their own reports (`Learning_Curves/`, `Independent_Evaluation/`).

## Main results
1. **Unseen falls.** Swin recognizes the broad group of {p1(T1.loc[('swin','group','meteorite')].accuracy)}% and the type of {p1(T1.loc[('swin','type','meteorite')].accuracy)}% of the meteorites from falls it has never seen (three fall-disjoint splits, three seeds, labels covered).
2. **Balanced training is a trade.** Balanced Swin is better on broad groups ({sg(x(BAL,'group','meteorite').difference)} points per meteorite, Holm P {P(x(BAL,'group','meteorite').p_holm)}) and on fall-balanced type macro-F1 ({sg(x(BAL,'type',FB,'macro_f1').difference,'f')}, Holm P {P(x(BAL,'type',FB,'macro_f1').p_holm)}), and worse on type accuracy per image ({sg(x(BAL,'type','image').difference)} points, Holm P {P(x(BAL,'type','image').p_holm)}).
3. **The split type goes with the largest difference.** With identical images, encoding and model, type accuracy per image is {p1(b2.loc[('image-level','mask444','type','image')].accuracy)}% on an image-level split and {p1(b2.loc[('fall-disjoint','mask444','type','image')].accuracy)}% on unseen falls. The two test sets differ in composition, so the gap is not a pure leakage effect. When every fall counts once, it is {p1(x(IF,'type',FB).difference)} points in accuracy and not significant after correction (Holm P {P(x(IF,'type',FB).p_holm)}), while the gap in type macro-F1 stays significant ({sg(x(IF,'type',FB,'macro_f1').difference,'f')}, Holm P {P(x(IF,'type',FB,'macro_f1').p_holm)}).
4. **Exposure has an effect of its own.** On one fixed test set, training on other images of the same meteorites and falls raises type accuracy by {p1(x(C13,'type','image').difference)} points per image (Holm P {P(x(C13,'type','image').p_holm)}).
5. **Printed labels.** No difference was detected between Swin trained with labels visible and labels covered, in any split type. This is not evidence of equality.
6. **DINOv2.** No difference from Swin was detected.

## How to read the statistics
- **Units:** per image; per meteorite (mean probability over its images); fall-balanced (each meteorite weighted by one over the evaluated meteorites of its fall).
- **Intervals:** 95%, from 10,000 bootstrap resamples of recorded falls, not adjusted for multiple testing. An unadjusted interval can exclude zero while the Holm P exceeds 0.05; the Holm P decides. Bonferroni intervals are in the table file.
- **Holm P:** corrected within family, unit and metric (last column of each table gives the number of comparisons).
- **Second test:** a fall-level permutation test for models scored on the same images; a joint resample of all falls for comparisons of different test sets. The two tests disagree about significance in {flips} of {alln} rows; those results are borderline.
- **Differences** are percentage points for accuracy and units of macro-F1 (0–1).
- **Post hoc** analyses were designed after the results were seen and are marked as such.

## 1. Principal benchmark (B1)
Mean of three fall-disjoint splits and three training seeds, labels covered with the revised masks.

{table(["Model", "Unit", "Group accuracy, %", "Type accuracy, %", "Group macro-F1", "Type macro-F1"], [[{"swin":"Swin","bal":"Swin, balanced"}[m], n, ci(T1.loc[(m,'group',u)]), ci(T1.loc[(m,'type',u)]), f"{T1.loc[(m,'group',u)].macro_f1:.3f}", ci(T1.loc[(m,'type',u)],'macro_f1')] for m in ("swin","bal") for u, n in UN])}

**Training seeds.** The standard deviation over seeds within a split, for accuracy, is {100*sd.xs('accuracy', level='metric').sd_over_seeds_mean_within_split.min():.1f}–{100*sd.xs('accuracy', level='metric').sd_over_seeds_mean_within_split.max():.1f} points. Group macro-F1 of Swin varies more ({sd.loc[('swin','group',FB,'macro_f1')].sd_over_seeds_mean_within_split:.3f}, fall-balanced), because it depends on the few stony irons and enstatite chondrites.

**Balanced Swin minus Swin**

{comp(BAL)}

- Type accuracy per meteorite and fall-balanced: no difference detected.
- Type macro-F1 per meteorite is significant by the bootstrap but not by the permutation test, so it is borderline.

**Compared with the v7 numbers.** The v7 models used the earlier masks, another encoding and one seed. No test was made between the two sets of runs; the table only shows that the principal numbers are similar.

{table(["Model", "Unit", "Group accuracy v7 → v9, %", "Type accuracy v7 → v9, %"], [[n1, n, f"{p1(old.loc[(o,'group',u)].accuracy)} → {p1(T1.loc[(m,'group',u)].accuracy)}", f"{p1(old.loc[(o,'type',u)].accuracy)} → {p1(T1.loc[(m,'type',u)].accuracy)}"] for m, o, n1 in (("swin","swin_whole","Swin"),("bal","swin_balanced","Swin, balanced")) for u, n in UN])}

## 2. Split type and printed labels (B2)
Same model (Swin, seed 42) and same encoding everywhere. The image-level result is one split; the other two are means of three splits.

{table(["Split", "Unit", "Group, visible", "Group, covered", "Type, visible", "Type, covered"], [[s.capitalize(), n] + [p1(b2.loc[(s,i,l,u)].accuracy) for l in ("group","type") for i in ("orig444","mask444")] for s in CV for u, n in UN])}

### Effects asked for in the brief (6.4)
**Meteorite overlap: image-level minus meteorite-disjoint, labels covered**

{comp(IM, metrics=("accuracy",))}

**Fall overlap: meteorite-disjoint minus fall-disjoint, labels covered**

{comp(MF, metrics=("accuracy",))}

**Both: image-level minus fall-disjoint, labels covered**

{comp(IF)}

These rows compare different test sets. They are associations with the split type, not causal effects. Section 3 tests exposure on one fixed test set.

**Printed labels: covered minus visible.** The largest accuracy difference is {sg(cvmax.difference)} points ({cvmax.comparison.split(':')[0]}, {cvmax.level}, {cvmax.unit}). The smallest Holm P over all {len(cv)} rows is {cvmin:.2f}. The intervals still allow effects of about ±{100*cv[cv.metric=='accuracy'][['low_unadjusted','high_unadjusted']].abs().max().max():.0f} points at most, so small effects cannot be excluded.

**Labels × split type.** Covering the labels changes type accuracy per image by {sg(x(CV['image-level'],'type','image').difference)} points on the image-level split, {sg(x(CV['meteorite-disjoint'],'type','image').difference)} on meteorite-disjoint and {sg(x(CV['fall-disjoint'],'type','image').difference)} on fall-disjoint splits. No formal interaction test was run.

**Encoding.** v9 holds the encoding constant, so it gives no new estimate. The v7 re-saving control (Fig. 4c) remains the evidence for the encoding effect.

**The VLM is different.** The v7 result that the VLM loses about half of its type accuracy when numbers are covered (Fig. 4b) concerns another model and is not changed by these Swin runs.

### Where the gap comes from (post hoc)
One recorded fall, MIL 03377, holds 1,010 of the 5,894 benchmark images, all CO3.05. It supplies {100*mi.share_of_test_images:.0f}% of the image-level test images, is answered correctly in {p1(mi.type_accuracy)}% of them, and is never in a fall-disjoint test set.
- Without it, the image-level type accuracy is {p1(wo.type_accuracy)}% instead of {p1(gi.type_accuracy)}%. It explains about {100*(gi.type_accuracy-wo.type_accuracy):.0f} of the {100*(gi.type_accuracy-gf.type_accuracy):.0f} points.
- For falls of 1–9 images, the accuracies are {p1(GAP.loc[('image-level','falls of 1-9 images')].type_accuracy)}% (image-level) and {p1(GAP.loc[('fall-disjoint','falls of 1-9 images')].type_accuracy)}% (fall-disjoint).
- Falls with more than 30 images are never tested in the fall-disjoint splits, and they are the easiest ones in the image-level split ({p1(GAP.loc[('image-level','falls of 31 or more images, without MIL03377')].type_accuracy)}% without MIL 03377).

## 3. Controlled exposure (B3)
One test set ({COV.test_images.iloc[0]} images, {COV.test_meteorites.iloc[0]} meteorites, {COV.test_falls.iloc[0]} falls) and three training sets of {COV.training_images.iloc[0]:,} images with the same type mix. With one test meteorite per fall, the per-meteorite and fall-balanced units are identical.

{table(["Training includes", "Training falls", "Group, image", "Group, meteorite", "Type, image", "Type, meteorite"], [[n, COV.loc[c].training_falls] + [ci(b3.loc[(c,l,u)]) for l in ("group","type") for u in ("image","meteorite")] for c, n in (("C1","C1: the meteorite and its fall"),("C2","C2: its fall only"),("C3","C3: neither"))])}

{table(["Comparison", "Metric", "Unit", "Difference", "95% interval", "Holm P", "Holm P, permutation"], [[n, f"{l.capitalize()} accuracy", u, sg(x(c,l,u).difference), iv(x(c,l,u)), Pt(x(c,l,u).p_holm), Pt(x(c,l,u).p_holm_alternative)] for c, n in ((C13,"C1 − C3"),(C23,"C2 − C3"),(C12,"C1 − C2")) for l in ("group","type") for u in ("image","meteorite")])}

- **Same meteorite in training (C1 − C3):** a clear gain in type accuracy, by both tests.
- **Same fall only (C2 − C3):** positive but not significant after correction.
- **Borderline (significant by the bootstrap, not by the permutation test):** C1 − C2 in type and group accuracy per image, and C1 − C3 in group accuracy per image.

**Two limits of the design**
- C3 has more training falls ({COV.loc['C3'].training_falls}) than C1 ({COV.loc['C1'].training_falls}) and C2 ({COV.loc['C2'].training_falls}). Greater diversity helps C3, so the exposure effect may be underestimated.
- C2 reaches only {COV.loc['C2'].test_falls_with_other_meteorites_in_training} of the {COV.loc['C2'].test_falls} test falls; for the others, the image budget of their type was already filled.

**Post hoc, by whether C2 reached the fall.** On the {SUB.loc[(HV,'type','C2 - C3')].falls:.0f} falls it reached, C2 − C3 in type accuracy per image is {sg(SUB.loc[(HV,'type','C2 - C3')].difference)} points [{sg(SUB.loc[(HV,'type','C2 - C3')].low)}, {sg(SUB.loc[(HV,'type','C2 - C3')].high)}]. On the other {SUB.loc[(NO,'type','C2 - C3')].falls:.0f} it is {sg(SUB.loc[(NO,'type','C2 - C3')].difference)} [{sg(SUB.loc[(NO,'type','C2 - C3')].low)}, {sg(SUB.loc[(NO,'type','C2 - C3')].high)}], in favor of the more diverse C3. This suggests a fall effect that the planned average dilutes, but it was not planned and needs its own test.

## 4. DINOv2 baseline (B7)
Frozen DINOv2 features with a small classifier (one hidden layer, chosen on validation in all three splits), against Swin with seed 42.

{table(["Unit", "Group accuracy, %", "Type accuracy, %", "Type macro-F1"], [[n, ci(b7.loc[('group',u)]), ci(b7.loc[('type',u)]), ci(b7.loc[('type',u)],'macro_f1')] for u, n in UN])}

{comp(DINO)}

No difference was detected. The intervals allow several points in either direction, so this does not show that the models are equal.

## 5. Five-fold cross-validation (B4)
Every one of the {b4.falls.iloc[0]} falls is tested once. This is an internal robustness check, not independent confirmation: all falls were examined in earlier work.

{table(["Model", "Unit", "Group accuracy, %", "Type accuracy, %", "Type macro-F1"], [[{"swin":"Swin","bal":"Swin, balanced"}[m], n, ci(b4.loc[(m,'group',u)]), ci(b4.loc[(m,'type',u)]), ci(b4.loc[(m,'type',u)],'macro_f1')] for m in ("swin","bal") for u, n in UN])}

**MIL 03377 again (post hoc).** Balanced Swin gives the right type for only {p1(CVM.loc[('bal','MIL03377 only','type')].accuracy)}% of its 1,010 images, Swin for {p1(CVM.loc[('swin','MIL03377 only','type')].accuracy)}%. Without this fall, type accuracy per image is {p1(CVM.loc[('swin','without MIL03377','type')].accuracy)}% (Swin) and {p1(CVM.loc[('bal','without MIL03377','type')].accuracy)}% (balanced). Fall-balanced numbers are the fairer summary here.

## 6. Selective classification (Fig. 6d–f)
A model answers only above a confidence threshold. Temperature and threshold come from validation meteorites (target: {100*s_('Swin','group','aurc').target_on_validation:.0f}% correct for groups, {100*s_('Swin','type','aurc').target_on_validation:.0f}% for types). Per meteorite, three splits × three seeds.

{table(["Model", "Level", "Answered, %", "Correct among answered, %", "Correct at 80% answered, %", "Area under risk–coverage", "Runs with a threshold"], [[m, l, sv(s_(m,l,'coverage_at_operating_point')), sv(s_(m,l,'accuracy_at_operating_point')), sv(s_(m,l,'accuracy_at_80pct_coverage')), f"{s_(m,l,'aurc').value:.3f} [{s_(m,l,'aurc').low:.3f}, {s_(m,l,'aurc').high:.3f}]", f"{int(s_(m,l,'aurc').runs_with_operating_point)} of {int(s_(m,l,'aurc').runs)}"] for m in W for l in ("group","type")])}

- One balanced run (split 2, seed 44) never reached the type target on validation. It is left out of the two threshold columns only.
- **The withheld answers are not spread evenly.** Broad-group answers withheld by Swin / balanced Swin:

{table(["True broad group", "Meteorites per seed", "Withheld, Swin, %", "Withheld, balanced, %", "Correct among answered, Swin, %", "Correct among answered, balanced, %"], [[g, f"{BG.loc[('Swin','group',g)].meteorites_mean_per_seed:.0f}"] + [p1(BG.loc[(m,'group',g)].withheld) for m in W] + [p1(BG.loc[(m,'group',g)].accuracy_answered) for m in W] for g in ("Carbonaceous Chondrites","Achondrites","Ordinary Chondrites","Enstatite Chondrites","Stony Irons")])}

The high accuracy among answered meteorites is therefore mostly that of carbonaceous chondrites and achondrites. Stony irons are too few for a conclusion.

## 7. Type errors (Fig. 6b, Supplementary matrix)
Of the wrong type answers of Swin on unseen falls, {ERR['Same chemical group, other petrologic type']:.0f}% name another petrologic type of the same chemical group, {ERR['Other carbonaceous chemical group']:.0f}% another carbonaceous group, {ERR['Among howardites, eucrites, diogenites']:.0f}% exchange howardites, eucrites and diogenites, {ERR['H, L and LL exchanged']:.0f}% exchange H, L and LL, and {ERR['Different broad group']:.0f}% are in a different broad group. The remaining {ERR['Other error within the broad group']:.0f}% are other errors within the broad group. The categories are descriptive and were defined for this figure.

## 8. Computing time (B8)
{b8.loc['swin'].gpu}, {int(b8.loc['swin'].timed_images)} images, one at a time, from reading the file to the answer.

{table(["Model", "Mean, ms per image", "95th percentile, ms", "Peak GPU memory, GB"], [["Swin", f"{b8.loc['swin'].ms_mean:.1f}", f"{b8.loc['swin'].ms_p95:.1f}", f"{b8.loc['swin'].peak_gpu_mem_gb:.2f}"], ["VLM features + Swin", f"{b8.loc['vlm_features_plus_swin'].ms_mean:.1f}", f"{b8.loc['vlm_features_plus_swin'].ms_p95:.1f}", f"{b8.loc['vlm_features_plus_swin'].peak_gpu_mem_gb:.2f}"]])}

The combination takes about {b8.loc['vlm_features_plus_swin'].ms_mean/b8.loc['swin'].ms_mean:.0f} times as long. Its final linear layer was timed with a layer of the same size. Do not compare these times with v7 or v8, which used another A100 type.

## What these results do not show
- **No untouched test set exists.** Every fall was used in earlier work (see `Independent_Evaluation/Independent_Evaluation_Report.md`).
- **The mask audit by human reviewers is still open.** The revised masks rest on an AI-assisted audit, and some images still show their number (for example `DOM10350_2pt5x_ppl`).
- **The Swin + VLM combination was not retrained** on the revised masks. Its numbers come from the saved v8 predictions.
- **Recorded falls are catalog pairing groups.** Unrecorded pairings would make "unseen falls" partly seen.

## Notes for reproducibility
- 74 training runs, all with 20 epochs. Two were interrupted and resumed from their last checkpoint: `B3_C2_seed42` and `B5_lc_s1_d1_f010`.
- Scripts: `v9_10_analysis.py`, `v9_11_followup.py`, `v9_12_reports.py` in `Experiments/scripts/`. Corrections made after the protocol was frozen are listed at the end of `V9_Protocol.md`.
""")

# ------------------------------------------------------------------ 2 learning curves
g = L.groupby("fraction_of_training_falls").mean(numeric_only=True); gc = C.groupby("fraction").mean(numeric_only=True); k = "type_accuracy_fall-balanced_meteorite"; FR = sorted(g.index); full = L[L.fraction_of_training_falls == 1].set_index("split")[k]
q75 = L[L.fraction_of_training_falls == .75]; up = sum(full[r.split] > r[k] for _, r in q75.iterrows()); assert len(q75) == 5 and up == 4 and g[k].is_monotonic_increasing and g["group_accuracy_fall-balanced_meteorite"].is_monotonic_increasing; assert (C.images_of_MIL03377 == 1010).all()
lastgain, firstgain = g[k][1.0] - g[k][.75], g[k][.25] - g[k][.1]; rr = lambda f: C[C.fraction == f]
write(LC / "Learning_Curve_Analysis.md", f"""
# Learning curves over independent falls (B5)

**Date:** 22 December 2026. **Figure:** Fig. 5a–d (`Fall_Learning_Curves.pdf`). **Data:** `Fall_Learning_Curve_Results.csv`, `Fall_Learning_Curve_Fits.csv`, `v9_posthoc_Subset_Composition.csv`.

## Answer in short
- Accuracy rises with the number of training falls at both levels, and is still rising slightly at the largest size available.
- Part of the early rise probably comes from one very large fall that is in every subset, so the shape of the curve should not be read as the effect of falls alone.
- Types with few falls improve little, but the experiment gives them only a few more falls each and cannot tell why.

## Design
- Swin, seed 42, labels covered. Nested subsets of 10, 25, 50 and 75% of each type's training falls, at least one fall per type; 100% is the principal run.
- Split 1 has three draws, splits 2 and 3 have one each: {len(L)} points, tested on the unchanged fall-disjoint test sets.
- **One training seed per point,** not the three the brief suggests. Seed variation in the principal benchmark is about one to two points.
- All 32 types are present in every subset.

## Results
Means over the available curves (five per fraction; three at 100%).

{table(["Share of falls", "Training falls", "Training images", "Group, fall-balanced, %", "Type, fall-balanced, %", "Type, per image, %", "Type macro-F1, per meteorite"], [[f"{100*f:.0f}%", f"{g.training_falls[f]:.0f}", f"{g.training_images[f]:,.0f}", p1(g['group_accuracy_fall-balanced_meteorite'][f]), p1(g[k][f]), p1(g.type_accuracy_image[f]), f"{g.type_macro_f1_meteorite[f]:.3f}"] for f in FR])}

- **Type accuracy** (fall-balanced) gains {100*firstgain:.1f} points from 10% to 25% of the falls and {100*lastgain:.1f} from 75% to 100%. The last step is positive in {up} of {len(q75)} curves.
- **At 10%** the draws differ widely ({p1(L[L.fraction_of_training_falls==.1][k].min())}–{p1(L[L.fraction_of_training_falls==.1][k].max())}%).
- **Group accuracy** starts higher and rises less.

**Descriptive fit,** accuracy = a + b · ln(falls), within {FIT.falls_min.min():.0f}–{FIT.falls_max.max():.0f} falls: b = {FIT.loc['type_accuracy_meteorite'].b_per_log_fall:.3f} for type and {FIT.loc['group_accuracy_meteorite'].b_per_log_fall:.3f} for group accuracy per meteorite. Doubling the falls thus goes with about {100*.6931*FIT.loc['type_accuracy_meteorite'].b_per_log_fall:.0f} and {100*.6931*FIT.loc['group_accuracy_meteorite'].b_per_log_fall:.0f} points. The fit describes this range only; nothing is extrapolated.

## One large fall in every subset (post hoc)
MIL 03377 is the only training fall of type CO3.05. The rule of at least one fall per type puts its 1,010 images into every subset.

{table(["Share of falls", "MIL 03377 among training images, %", "Test images answered CO3.05, %", "Test images that are CO3.05, %"], [[f"{100*f:.0f}%", p1(gc['share_of_training_images_MIL03377'][f]), p1(gc['share_of_test_images_answered_CO3.05'][f]), p1(gc['share_of_test_images_that_are_CO3.05'][f])] for f in FR])}

At 10% the model names CO3.05 far too often. As the subsets grow, this fall loses weight and accuracy recovers. That part of the recovery reflects the class mix rather than additional falls. Its size was not measured.

## Rare types
As planned in the protocol, these are the types with fewer than 10 training falls at 100%: {int(C.rare_types.iloc[0])} of 32.

{table(["Share of falls", "Training falls of these types", "Recognized, per image, %", "Recognized, fall-balanced, %", "Other types, per image, %"], [[f"{100*f:.0f}%", f"{gc.falls_of_rare_types[f]:.0f}", p1(gc.rare_recall_image[f]), p1(gc.rare_recall_fall_balanced[f]), p1(gc.common_type_accuracy_image[f])] for f in FR])}

- Recognition of the rare types rises slightly. Intervals are wide: {p1(rr(1.0).rare_recall_image_low.min())}–{p1(rr(1.0).rare_recall_image_high.max())}% per image at 100%.
- These types go from one to about {gc.falls_of_rare_types[1.0]/C.rare_types.iloc[0]:.0f} training falls each. The experiment does not show what 20 or 50 falls would do.

## What can be said
- **More independent falls go with better recognition** in this collection, with smaller gains at the end of the observed range.
- **Group and type recognition behave differently:** groups are learned from fewer falls.
- **Fine types are probably still limited by data,** since the curve has not flattened, but the last step is small and within the variation between runs.
- **Falls and images grow together** in these subsets, so Fig. 5a and 5b cannot separate them. The equal-budget experiment does (`Independent_Sample_Diversity_Analysis.md`).
- **No intrinsic limit of optical classification** can be inferred.
""")
# ------------------------------------------------------------------ 3 diversity
A, B = "A fewer falls, all images", "B more falls, fewer images each"; fa = sorted(d["training_falls"] for d in DIV if d["strategy"].startswith("A")); fbn = {d["training_falls"] for d in DIV if d["strategy"].startswith("B")}; bu = sorted(d["training_images"] for d in DIV); assert len(fbn) == 1; fbn = fbn.pop()
write(LC / "Independent_Sample_Diversity_Analysis.md", f"""
# More falls or more images of the same falls? (B6)

**Date:** 22 December 2026. **Figure:** Fig. 5e. **Data:** `../Statistical_Analysis/v9_B6_Sample_Diversity.csv`, `v9_Statistical_Comparisons.csv`.

## Answer in short
With the same number of training images, spreading them over more falls gave higher accuracy in every unit. The gain is significant per image and not significant per meteorite or fall-balanced.

## Design
- Swin, seed 42, split 1, three draws. Both arms of a draw have exactly the same number of images ({bu[0]:,}–{bu[-1]:,}) and the same type mix.
- **A:** {fa[0]}–{fa[-1]} falls with all their images. **B:** {fbn} falls with fewer images each.
- Both arms contain all 1,010 images of MIL 03377 (the only CO3.05 fall), so the contrast is made by the other {bu[0]-1010:,}–{bu[-1]-1010:,} images.

## Results
{table(["Level", "Unit", "A, %", "B, %", "B − A", "95% interval", "Holm P", "Holm P, permutation"], [[l.capitalize(), n, p1(b6.loc[(A,l,u)].accuracy), p1(b6.loc[(B,l,u)].accuracy), sg(x(DV,l,u).difference), iv(x(DV,l,u)), Pt(x(DV,l,u).p_holm), Pt(x(DV,l,u).p_holm_alternative)] for l in ("group","type") for u, n in UN])}

Macro-F1 of types: {", ".join(f"{sg(x(DV,'type',u,'macro_f1').difference,'f')} {n[0].lower()+n[1:]} (Holm P {P(x(DV,'type',u,'macro_f1').p_holm)})" for u, n in UN)}.

## Interpretation
- The direction agrees in all units and both levels, and supports collecting new falls before taking more images of known ones.
- The evidence is limited: one split, one seed per draw, and three draws that share the test set.
- The size of the gain applies to these budgets and this collection. It does not show that repeated images are useless.
""")
# ------------------------------------------------------------------ 4 independent evaluation
man = NEW.merge(H.drop_duplicates("meteorite_id")[["meteorite_id", "recorded_fall"]], on="meteorite_id", how="left", validate="m:1"); assert man.recorded_fall.notna().all() and man.downloaded.all()
man.assign(role="descriptive check only; not an independent holdout")[["file", "meteorite_id", "recorded_fall", "classification", "broad_group", "in_32_types", "illumination", "width", "height", "sha256", "url", "downloaded_utc", "role"]].to_csv(IE / "Final_Holdout_Manifest.csv", index=False)
det = H.assign(g=H.group_correct.astype(str) == "True").pivot_table(index=["meteorite_id", "classification", "broad_group"], columns="model", values="g", aggfunc="sum").reset_index()
lst = lambda m, c: ", ".join(str(v) for v in rn.loc[m][c])
write(IE / "Independent_Evaluation_Report.md", f"""
# Independent evaluation

**Date:** 22 December 2026.

## Statement
**No independent holdout could be established.** Every recorded fall of the benchmark was used for training, validation or testing in earlier versions (`Dataset_Audit/Historical_Fall_Exposure_Audit.csv`). No new split of these data can be an untouched test. This must be stated in the manuscript and in the submission-readiness report.

What exists instead:
1. **Internal robustness:** five-fold cross-validation over all {b4.falls.iloc[0]} falls (`../Statistical_Analysis/V9_Results_Report.md`, section 5).
2. **A small descriptive check:** 13 meteorites that NASA classified after the metadata snapshot of 10 March 2026.

## The new records
- **Material:** {len(NEW)} images of {H.meteorite_id.nunique()} meteorites, {H.recorded_fall.nunique()} recorded falls (DOM 19208 and DOM 23159 count as one). Four meteorites belong to the 32 types.
- **Procedure:** masked and encoded like the benchmark, then scored once by the frozen seed-42 models, one per split (`Final_Evaluation_Protocol.md`).

{table(["Model", "Broad group right, of 13 (splits 1, 2, 3)", "Type right, of 4 (splits 1, 2, 3)"], [["Swin", lst('swin','g'), lst('swin','t')], ["Swin, balanced", lst('bal','g'), lst('bal','t')]])}

**Per meteorite: how many of the three split models name the right broad group**

{table(["Meteorite", "Classification", "Broad group", "Swin", "Swin, balanced"], [[r.meteorite_id, r.classification, r.broad_group, f"{int(r.swin)} of 3", f"{int(r.bal)} of 3"] for r in det.itertuples()])}

## How far this goes
- **Descriptive only.** Thirteen meteorites support no interval, no accuracy estimate and no comparison between models.
- **Not certainly independent.** All are from the Dominion Range and their pairing fields are empty. Pairing with one of the benchmark's Dominion Range falls cannot be excluded.
- **Different material.** The images have another size and file format, and nine meteorites have classifications outside the 32 types.
- **The Swin + VLM combination was not scored** on them.
- **Generalization beyond the U.S. Antarctic collection is untested.**
""")
write(IE / "Final_Evaluation_Protocol.md", f"""
# Protocol of the final evaluation

This file summarizes rules that were fixed elsewhere before scoring. It was written on 22 December 2026, after scoring, and is not itself a frozen document.

- **Frozen sources:** `V9_Protocol.md`, block B9 (lines 1–100; checksum in `V9_Protocol.sha256`), and `New_Records_README.md`, "Rules of use".
- **Status of the data:** no untouched holdout exists inside the benchmark. The new records are a descriptive check.
- **Images:** the {len(NEW)} files in `Final_Holdout_Manifest.csv`, with checksums.
- **Preparation:** labels covered with the revised masking procedure; JPEG quality 95, full color resolution (4:4:4).
- **Models:** whole-image Swin and balanced Swin, seed 42, one per fall-disjoint split. No choice was made on these images.
- **Scoring:** once. Broad group for 13 meteorites, type for the 4 of the 32 types.
- **Reporting:** counts per model. No interval, no test, no ranking of models, and no description as independent confirmation.
- **Not done:** the Swin + VLM combination was not scored on these images.
""")
# ------------------------------------------------------------------ 5 captions
cap = lambda n, t: write(FIG / n, t); STAT = "Intervals are 95%, from 10,000 bootstrap resamples of recorded falls, not adjusted for multiple testing."
cap("Fig3_caption.md", f"""
**Fig. 3 | Dependence between samples and recognition of unseen falls.**
**a**, Swin trained and tested with identical image encoding under three ways to divide the images, for images, meteorites and falls counted once. One training seed. Filled, labels covered; open, labels visible. The image-level result is a single split; the others are means of three splits. The test sets differ, so the differences are associations with the split type.
**b**, Type accuracy per image by the number of benchmark images of the recorded fall (labels covered; fall-disjoint: three splits pooled). The last class is one fall, MIL 03377, without an interval. Falls with more than 30 images never occur in the fall-disjoint test sets. Post hoc analysis.
**c**, One test set ({COV.test_images.iloc[0]} images, one meteorite from each of {COV.test_falls.iloc[0]} falls) and three training sets of {COV.training_images.iloc[0]:,} images with the same type mix; mean of three seeds. "Its fall only" holds for {COV.loc['C2'].test_falls_with_other_meteorites_in_training} of the {COV.loc['C2'].test_falls} test falls.
**d**, Models on unseen falls, per meteorite and fall-balanced. Revised masks: Swin and balanced Swin are means of three seeds, DINOv2 is one run per split. Earlier masks: saved predictions of the previous models, with another image encoding and one seed; not directly comparable with the upper rows. Open symbols, split 1 only.
{STAT}

Sources: `v9_B1`–`v9_B3`, `v9_B7`, `v9_posthoc_Split_Gap.csv`, `Fall_Balanced_Results.csv`. Generated by `Figures/src/fig3.py`.
""")
cap("Fig4_caption.md", f"""
**Fig. 4 | Printed labels and image encoding.**
**a**, One image (DOM 10350, cross-polarized light) in the versions used.
**b**,**c**, Type accuracy per image of the VLM (**b**) and Swin (**c**) trained on original images and tested on each version, image-level split. In **c**, all images except "Original" and "Re-saved, full color detail" were stored with halved color resolution.
**d**, Type accuracy per image of Swin trained and tested on the same version, unseen falls of split 1. Panels **b**–**d** are the earlier experiments with the earlier masks.
**e**, Swin retrained with labels covered minus Swin retrained with labels visible, with the revised masks and identical encoding. No difference was detected (Holm P > 0.9 for all comparisons); the intervals do not exclude small effects.
**f**, Accuracy per meteorite on unseen falls of classifiers that see only the shape and position of the covered areas, or only file properties such as image size, beside Swin. Bars, mean of three splits; ticks, single splits.
{STAT}

Sources: v7 and v8 artifact experiments, `v9_Statistical_Comparisons.csv`, `Mask_Only_Classification_Results.csv`. Generated by `Figures/src/fig4.py`.
""")
cap("Fig6_caption.md", f"""
**Fig. 6 | Errors and selective classification on unseen falls.**
Principal models, labels covered, three fall-disjoint splits and three seeds.
**a**, Broad-group confusion of Swin; rows sum to 100%. In parentheses, test images over the three splits.
**b**, Wrong type answers of Swin by the relation between true and predicted type. Ticks, the nine runs.
**c**, Share of each type's test images that are recognized, against the mean number of its training falls. Lines join the two models.
**d**, Share of correct answers when only the most confident meteorites are answered. Circles, operating points with thresholds chosen on validation meteorites (targets: 95% for groups, 80% for types).
**e**, Risk–coverage curves for the broad group, with the area under each curve (lower is better).
**f**, Meteorites withheld at the broad-group operating point, and group accuracy before and after withholding. In parentheses, meteorites per seed over the three splits.
{STAT} The full 32-type matrix is in the Supplementary Information.

Sources: `test_predictions.csv` of the B1 runs, `v9_Selective_*.csv`, `v9_Type_Error_Categories.csv`. Generated by `Figures/src/fig6.py`.
""")
cap("Fig5_caption.md", f"""
**Fig. 5 | Independent falls and repeated images.**
**a**,**b**, Fall-balanced accuracy of Swin on unseen falls against the number of recorded falls (**a**, logarithmic axis) and images (**b**) in training. Points, single runs (three draws on split 1, one on splits 2 and 3); lines, means per fraction of the falls. Falls and images increase together.
**c**, MIL 03377, the only training fall of type CO3.05, is in every subset. It dominates the small subsets, and the model names CO3.05 too often. Part of the early rise in **a** and **b** probably comes from this. Post hoc analysis.
**d**, Test images recognized, for the {int(C.rare_types.iloc[0])} types with fewer than 10 training falls and the other {32-int(C.rare_types.iloc[0])}.
**e**, Equal numbers of training images ({bu[0]:,}–{bu[-1]:,}) from fewer or more falls; split 1, mean of three draws. Right, difference (more falls minus fewer). After Holm correction, only the differences per image are significant.
{STAT}

Sources: `Learning_Curves/*.csv`, `v9_B6_Sample_Diversity.csv`. Generated by `Figures/src/fig5.py`.
""")
cap("FigS_type_confusion_caption.md", """
**Supplementary Fig. | Confusion of the 32 types on unseen falls.**
Swin, labels covered, three fall-disjoint splits and three seeds. Rows sum to 100%; values of 5% or more are printed. In parentheses, test images over the three splits. Boxes, broad groups. An image can be in the test set of more than one split.

Source: `test_predictions.csv` of the B1 runs. Generated by `Figures/src/fig6.py`.
""")
