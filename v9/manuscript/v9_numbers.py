"""Every number of the v9 manuscript, read from the result files (v9 results: v9; earlier experiments: v7 and v8). Functions return formatted text; each use is logged for the audit."""
from pathlib import Path

import pandas as pd

V9 = Path(__file__).resolve().parents[1]; V8 = V9.parent / "v8"; ROOT = V9.parent / "v7"; EXP = ROOT / "Experiments"; AN = EXP / "analysis"; RUNS = EXP / "results_20261218/runs"
R = pd.read_csv(ROOT / "Experiment_Results.csv"); A = pd.read_csv(AN / "stats/Three_Split_Averages.csv"); S = pd.read_csv(ROOT / "Statistical_Analysis.csv")
K = pd.read_csv(AN / "stats/Combined_Three_Splits.csv"); SEL = pd.read_csv(AN / "reliability/selective_classification.csv"); CAL = pd.read_csv(AN / "reliability/calibration.csv")
FALLS = pd.read_csv(AN / "reliability/accuracy_by_training_falls.csv"); LIGHT = pd.read_csv(AN / "reliability/accuracy_by_light.csv"); MD = pd.read_csv(AN / "reliability/meteorite_disjoint_shared_falls.csv")
ERR = pd.read_csv(AN / "reliability/type_error_categories.csv", index_col=0)["images"]; SH = pd.read_csv(AN / "reliability/shap_with_intervals.csv"); HY = pd.read_csv(AN / "hybrid/test_replacements.csv")
DRV = pd.read_csv(AN / "vlm_label_checks_from_drive.csv").set_index("run"); SW = pd.read_csv(AN / "swin_resave_check/scores.csv"); SWC = pd.read_csv(AN / "swin_resave_check/comparisons.csv")
META = pd.read_csv(EXP / "shortcut_metadata.csv"); M = pd.read_csv(ROOT / "Split_Manifest.csv", dtype=str, keep_default_na=False); M50 = M[M.subset == "min50"]
PATCH, WHOLE, BAL, DEN = "Swin, patches", "Swin, whole image", "Swin, whole image, balanced", "DenseNet121, fine"
LOG = []


def log(what, val):
    LOG.append((what, val)); return val


def p1(x, d=1): return f"{x * 100:.{d}f}"


def rng(lo, hi, d=1): return f"{lo * 100:.{d}f}–{hi * 100:.{d}f}"


def avg(model, level, unit="meteorite", metric="accuracy", ci=True, d=1):
    r = A[(A.model == model) & (A.level == level) & (A.unit == unit)].iloc[0]; v = r[metric]
    if metric == "macro_f1": t = f"{v:.2f}" + (f" ({r[metric+'_low']:.2f}–{r[metric+'_high']:.2f})" if ci else "")
    else: t = f"{p1(v, d)}%" + (f" ({rng(r[metric+'_low'], r[metric+'_high'], d)})" if ci else "")
    return log(f"avg {model}|{level}|{unit}|{metric}", t)


def run(name, level, unit="image", metric="accuracy", ci=False, d=1):
    r = R[(R.run == name) & (R.level == level) & (R.unit == unit)].iloc[0]; v = r[metric]
    if metric == "macro_f1": t = f"{v:.2f}" + (f" ({r[metric+'_low']:.2f}–{r[metric+'_high']:.2f})" if ci else "")
    else: t = f"{p1(v, d)}%" + (f" ({rng(r[metric+'_low'], r[metric+'_high'], d)})" if ci else "")
    return log(f"run {name}|{level}|{unit}|{metric}", t)


def sgn(x, d=1): t = f"{x:.{d}f}"; return t.lstrip("-") if float(t) == 0 else t.replace("-", "−")


def pval(p):
    return "P < 0.001" if p < .001 else (f"P = {p:.3f}" if p < .0995 else f"P = {p:.2f}")


def cmp_(comparison, level="type", unit="image", metric="accuracy", what="full", flip=False, d=1, fam=None):
    q = S[(S.comparison == comparison) & (S.level == level) & (S.unit == unit) & (S.metric == metric)]
    if fam: q = q[q.family.str.startswith(fam)]
    assert len(q) == 1, (comparison, level, unit, metric, len(q)); r = q.iloc[0]; k = 100 if metric == "accuracy" else 1; dd = d if metric == "accuracy" else 2; s = -1 if flip else 1
    df, lo, hi = s * r.difference * k, *(sorted([s * r.low * k, s * r.high * k])); u = " points" if metric == "accuracy" else ""
    t = {"full": f"{sgn(df, dd)}{u}, 95% CI {sgn(lo, dd)} to {sgn(hi, dd)}, {pval(r.p_holm)}", "diff": f"{sgn(df, dd)}", "abs": f"{abs(df):.{dd}f}", "ci": f"{sgn(lo, dd)} to {sgn(hi, dd)}", "p": pval(r.p_holm)}[what]
    return log(f"cmp {comparison}|{level}|{unit}|{metric}|{what}", t)


def swc(comparison, what="full", model="e30", level="fine", d=1):
    r = SWC[(SWC.model == model) & (SWC.comparison == comparison) & (SWC.level == level) & (SWC.metric == "accuracy")].iloc[0]
    t = f"{sgn(r.difference*100, d)} points, 95% CI {sgn(r.low*100, d)} to {sgn(r.high*100, d)}, {pval(r.p_holm)}" if what == "full" else sgn(r.difference * 100, d)
    return log(f"swin check {model} {comparison}", t)


def sw(images, model="e30", level="fine"): return log(f"swin check {model} {images} {level}", f"{p1(SW[(SW.model == model) & (SW.images == images) & (SW.level == level)].iloc[0].accuracy)}%")


def drv(r): return log(f"drive {r}", f"{p1(DRV.type_accuracy[r])}%")


def falls(b, level="fine", model=WHOLE, ci=False):
    r = FALLS[(FALLS.model == model) & (FALLS.training_falls == b) & (FALLS.level == level)].iloc[0]; return log(f"falls {model} {b} {level}", f"{p1(r.accuracy, 0)}%" + (f" ({rng(r.low, r.high, 0)})" if ci else ""))


def md(which, level="fine", ci=True):
    r = MD[(MD.images_of == which) & (MD.level == level)].iloc[0]; return log(f"metdisj {which} {level}", f"{p1(r.accuracy)}%" + (f" (95% CI {rng(r.low, r.high)})" if ci else ""))


def light(kind, l, level="fine", model=WHOLE):
    r = LIGHT[(LIGHT.model == model) & (LIGHT["set"] == kind) & (LIGHT.light == l) & (LIGHT.level == level)].iloc[0]; return log(f"light {kind} {l} {level}", (r.accuracy * 100, r.low * 100, r.high * 100))


def sel(level, col, model=WHOLE, d=0): return log(f"selective {model} {level} {col}", f"{p1(SEL[(SEL.model == model) & (SEL.level == level)][col].mean(), d)}%")


def cal(level, t, col, model=WHOLE): return log(f"calibration {model} {level} {t} {col}", f"{CAL[(CAL.model == model) & (CAL.level == level) & (CAL.temperature == t)][col].mean():.3f}")


def err(k): return log(f"type errors {k}", f"{ERR[k] / ERR.sum() * 100:.0f}%")


def shap(measure, head, cond, d=2): return log(f"shap {measure} {head} {cond}", f"{SH[(SH.measure == measure) & (SH['head'] == head) & (SH.condition == cond)].iloc[0]['mean']:.{d}f}")


def comb(system, level, metric="accuracy"): return log(f"combined {system} {level}", f"{p1(K[(K.system == system) & (K.level == level)].iloc[0][metric])}%")


def meta(prot, level, feat="all"): return log(f"metadata {prot} {level} {feat}", f"{p1(META[(META.protocol == prot) & (META.level == level) & (META.features == feat)].iloc[0].accuracy)}%")


# ---------------------------------------------------------------- v8: adaptations of the VLM (added 20 Dec 2026)
import json  # noqa: E402
import numpy as np  # noqa: E402
AN8 = V8 / "Experiments/analysis_v8"; RUNS8 = V8 / "Experiments/results_20261220_0531/runs"
J8 = pd.read_csv(AN8 / "v8_Experiment_Results.csv"); JS = pd.read_csv(AN8 / "v8_Statistical_Analysis.csv")
CR = pd.read_csv(AN8 / "v8_Confirmation_Results.csv"); CS = pd.read_csv(AN8 / "v8_Confirmation_Statistics.csv")
REF32, REFSW = "V_masked_B0_only32_test", "S_resizeA_masked_B0"
LEVEL8 = {"fine": "type", "coarse": "group", "type": "type", "group": "group"}
# the Swin averages of v8 and v7 come from the same code and must agree
for _l in ("type", "group"):
    for _u in ("image", "meteorite"):
        _a = A[(A.model == WHOLE) & (A.level == _l) & (A.unit == _u)].iloc[0]; _b = CR[(CR.system == "swin") & (CR.split == "three-split average") & (CR.level == _l) & (CR.unit == _u)].iloc[0]
        assert all(abs(_a[k] - _b[k]) < 2e-6 for k in ("accuracy", "accuracy_low", "accuracy_high", "macro_f1", "macro_f1_low", "macro_f1_high")), (_l, _u)


def _fmt(v, lo, hi, metric, ci, d):
    if metric == "macro_f1": return f"{v:.2f}" + (f" ({lo:.2f}–{hi:.2f})" if ci else "")
    return f"{p1(v, d)}%" + (f" ({rng(lo, hi, d)})" if ci else "")


def t8(system, level="type", unit="image", metric="accuracy", ci=False, d=1):
    """split 1, v8 systems and the two references (v8_Experiment_Results.csv)"""
    r = J8[(J8.system == system) & (J8.level == LEVEL8[level]) & (J8.unit == unit)].iloc[0]
    return log(f"v8 split1 {system}|{level}|{unit}|{metric}", _fmt(r[metric], r[metric + "_low"], r[metric + "_high"], metric, ci, d))


def conf(system, split, level="type", unit="meteorite", metric="accuracy", ci=False, d=1):
    """three splits: system in swin, chosen, probe, base; split in 'split 1', 'split 2', 'split 3', 'three-split average'"""
    r = CR[(CR.system == system) & (CR.split == split) & (CR.level == LEVEL8[level]) & (CR.unit == unit)].iloc[0]
    return log(f"v8 conf {system}|{split}|{level}|{unit}|{metric}", _fmt(r[metric], r[metric + "_low"], r[metric + "_high"], metric, ci, d))


def _diff(r, metric, what, p, d):
    k = 100 if metric == "accuracy" else 1; dd = d if metric == "accuracy" else 3; u = " points" if metric == "accuracy" else ""
    df, lo, hi = r.difference * k, r.low * k, r.high * k
    return {"full": f"{sgn(df, dd)}{u}, 95% CI {sgn(lo, dd)} to {sgn(hi, dd)}, {pval(p)}", "diff": sgn(df, dd), "abs": f"{abs(df):.{dd}f}", "ci": f"{sgn(lo, dd)} to {sgn(hi, dd)}", "p": pval(p)}[what]


def jst(technique, reference, level="type", unit="image", metric="accuracy", what="full", d=1):
    """family J (split 1): technique minus reference ('vlm' or 'swin'), Holm-adjusted P"""
    ref = {"vlm": "VLM of v7, 32-type answers (reference)", "swin": "Swin, whole image (reference)"}[reference]
    q = JS[(JS.technique == technique) & (JS.reference == ref) & (JS.level == LEVEL8[level]) & (JS.unit == unit) & (JS.metric == metric)]; assert len(q) == 1
    return log(f"v8 famJ {technique}-{reference}|{level}|{unit}|{metric}|{what}", _diff(q.iloc[0], metric, what, q.iloc[0].p_holm, d))


def kst(comparison, splits, level="type", unit="meteorite", metric="accuracy", what="full", d=1):
    """family K and the three-split summary; P: Holm within family K (per split) or within K plus the average (splits '1+2+3')"""
    q = CS[(CS.comparison == comparison) & (CS.splits.astype(str) == splits) & (CS.level == LEVEL8[level]) & (CS.unit == unit) & (CS.metric == metric)]; assert len(q) == 1, (comparison, splits, len(q)); r = q.iloc[0]
    p = r.p_holm if r.part == "K confirmation" else (r.p_holm_with_average if r.part.startswith("summary") else r.p_bootstrap)
    return log(f"v8 famK {comparison}|{splits}|{level}|{unit}|{metric}|{what}", _diff(r, metric, what, p, d))


def mcn(comparison, splits, level="type"):
    """McNemar per meteorite: (only first right, only second right, P) of one split"""
    q = CS[(CS.comparison == comparison) & (CS.splits.astype(str) == splits) & (CS.level == LEVEL8[level]) & (CS.unit == "meteorite") & (CS.metric == "accuracy")].iloc[0]
    a, b, p = q["mcnemar_first_only / second_only / p, per split"].split("/"); return log(f"v8 mcnemar {comparison}|{splits}|{level}", (int(a), int(b), pval(float(p))))


def holm_min(part="K confirmation"):
    """smallest Holm-adjusted P of a family, with the comparison it belongs to"""
    q = CS[CS.part == part].sort_values("p_holm").iloc[0]; return log(f"v8 smallest Holm P {part}", (pval(q.p_holm), q.splits, q.level, q.unit, q.metric))


def jholm_any_better():
    """True if any technique of family J is better than a reference after Holm (P < 0.05 and difference > 0)"""
    return log("v8 famJ any improvement after Holm", bool(((JS.p_holm < .05) & (JS.difference > 0)).any()))


def choice8(run, split=0, key="validation_macro_f1", file="fusion_choice.json", d=3):
    j = json.loads((RUNS8 / run / file).read_text()); k = "fusion_per_split" if file == "fusion_choice.json" else "chosen_per_split"; v = j[k][str(split)][key]
    return log(f"v8 choice {run}|{split}|{file}|{key}", f"{v:.{d}f}" if isinstance(v, float) and key != "w" else v)


def probe_penalties():
    """L2 penalties chosen by the v8 probes (wider grid 10^-8 to 10^-1), all runs and splits"""
    out = []
    for f in sorted(RUNS8.glob("T2_probe_*/choice.json")):
        for s, c in json.loads(f.read_text())["chosen_per_split"].items(): out.append(float(c["classifier"].split("|")[1]))
    return log("v8 probe penalties chosen", (min(out), max(out), len(out)))


T1DIR = V8 / "Experiments/results_local/T1_fusion"


def val8(system):
    """validation criterion (type macro-F1 per meteorite, validation falls of split 1) of the chosen candidate of each technique"""
    if system == "T1": v = json.loads((T1DIR / "choice.json").read_text())["chosen"]["type_f1_meteorite"]
    elif system.startswith("T2_"): v = json.loads((RUNS8 / f"T2_probe_{system[3:]}" / "fusion_choice.json").read_text())["fusion_per_split"]["0"]["validation_macro_f1"]
    else: v = json.loads((RUNS8 / f"{system}_choice" / "choice.json").read_text())["chosen"]["type_f1_meteorite"]
    return log(f"v8 validation criterion {system}", v)


def best_technique():
    v = {k: val8(k) for k in ("T1", "T2_base", "T2_v7tuned", "T2_T3", "T2_T5", "T3", "T4a", "T5")}; return log("v8 best on validation", max(v, key=v.get))


def overlap_val1(split):
    """share of the test images of split 2 or 3 (split = 1, 2 as seeds) that are validation images of split 1"""
    t = M50[M50[f"fall_disjoint_seed{split}"] == "test"]; return log(f"v8 test images of seed {split} that are split-1 validation", f"{(t.fall_disjoint_seed0 == 'val').mean() * 100:.0f}%")


def pow10(x):
    e = int(round(np.log10(x))); assert abs(x - 10.0 ** e) < 1e-12 * max(1, x); sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"); return f"10{str(e).translate(sup)}"


# ---------------------------------------------------------------- v9: principal benchmark, split type, exposure, learning curves (22 Dec 2026)
SA, LC9, IE9, AV9, SP9 = V9 / "Statistical_Analysis", V9 / "Learning_Curves", V9 / "Independent_Evaluation", V9 / "Annotation_Validation", V9 / "Experiments/splits_v9"
RUNS9 = V9 / "Experiments/results_20261221_1949/runs"; FB = "fall-balanced meteorite"; UN9 = [("image", "Image"), ("meteorite", "Meteorite"), (FB, "Fall-balanced")]; _u = lambda u: {"fb": FB}.get(u, u)
_r = lambda f, *k: pd.read_csv(SA / f).set_index(list(k)) if k else pd.read_csv(SA / f)
B1ALL = _r("v9_B1_Principal_Results.csv"); B1 = B1ALL[B1ALL.summary == "three-split mean"].set_index(["model", "level", "unit"]).sort_index(); SD9 = _r("v9_B1_Seed_Variability.csv", "model", "level", "unit", "metric").sort_index()
B2 = _r("v9_B2_Matched_Preprocessing.csv", "split_type", "images", "level", "unit").sort_index(); B3 = _r("v9_B3_Controlled_Exposure.csv", "condition", "level", "unit").sort_index(); B4 = _r("v9_B4_CrossValidation.csv", "model", "level", "unit").sort_index()
B6 = _r("v9_B6_Sample_Diversity.csv", "arm", "level", "unit").sort_index(); B7ALL = _r("v9_B7_DINOv2.csv"); B7 = B7ALL[B7ALL.split.isna()].set_index(["level", "unit"]).sort_index(); B8 = _r("v9_B8_Timing.csv", "model")
X9 = _r("v9_Statistical_Comparisons.csv"); X9I = X9.set_index(["comparison", "level", "unit", "metric"]).sort_index(); FBO = _r("Fall_Balanced_Results.csv"); FBO3 = FBO[FBO.split == "mean of three splits"].set_index(["model", "level", "unit"]).sort_index(); SC9 = _r("Statistical_Comparisons.csv")
SEL9 = _r("v9_Selective_Results.csv", "model", "level", "weighting", "metric").sort_index(); BG9 = _r("v9_Selective_By_Group.csv", "model", "level", "true_broad_group").sort_index(); ERR9 = _r("v9_Type_Error_Categories.csv", "category").share_of_wrong_type_answers
GAP9 = _r("v9_posthoc_Split_Gap.csv", "split_type", "test_images_of"); COV9 = _r("v9_posthoc_Exposure_Coverage.csv", "condition"); SUB9 = _r("v9_posthoc_Exposure_Subset.csv", "subset", "level", "comparison").sort_index(); CVM9 = _r("v9_posthoc_CV_MIL03377.csv", "model", "test_images_of", "level").sort_index()
CAL9 = _r("v9_Calibration_Results.csv"); ILL9 = _r("v9_Illumination.csv", "model", "level", "set", "light").sort_index(); PT9 = _r("v9_Per_Type_Results.csv"); PA9 = _r("v9_Partition_Audit.csv", "split"); CN9 = json.loads((SA / "v9_Manuscript_Counts.json").read_text())
LCR = pd.read_csv(LC9 / "Fall_Learning_Curve_Results.csv"); LCM = LCR.groupby("fraction_of_training_falls").mean(numeric_only=True); SBC = pd.read_csv(LC9 / "v9_posthoc_Subset_Composition.csv"); SBCM = SBC.groupby("fraction").mean(numeric_only=True); FIT9 = pd.read_csv(LC9 / "Fall_Learning_Curve_Fits.csv").set_index("metric")
MO9 = pd.read_csv(AV9 / "Mask_Only_Classification_Results.csv"); NEWH = pd.read_csv(IE9 / "Final_Holdout_Results.csv"); FLOW = pd.read_csv(V9 / "Dataset_Audit/Dataset_Flow.csv"); RSA = _r("Repeated_Split_Analysis.csv", "unit"); MSUM = json.loads((AV9 / "Corrected_Annotation_Masks/Corrected_Mask_Summary.json").read_text())
BEN = M50[M50.excluded_reason == ""]
BALC, DINOC, DIVC = "balanced Swin - Swin, mean of 3 splits x 3 seeds", "DINOv2 - Swin (seed 42), mean of 3 splits", "B more falls - A fewer falls (same images budget)"
C13, C23, C12 = "C1 same meteorite in training - C3 neither", "C2 same fall, other meteorite - C3 neither", "C1 - C2"
IFC, MFC, IMC = (f"mask444: {a} (different test sets)" for a in ("image-level - fall-disjoint", "meteorite-disjoint - fall-disjoint", "image-level - meteorite-disjoint")); COVC = {s: f"{s}: labels covered - labels visible" for s in ("image-level", "meteorite-disjoint", "fall-disjoint")}


def q9(r, metric="accuracy", ci=True, d=1, first=False):
    """one result row -> text; first=True spells out the interval"""
    v, lo, hi = r[metric], r[metric + "_low"], r[metric + "_high"]; w = "95% confidence interval (CI) " if first else ""
    return (f"{v:.2f}" + (f" ({w}{lo:.2f}–{hi:.2f})" if ci else "")) if metric.startswith("macro") else (f"{p1(v, d)}%" + (f" ({w}{rng(lo, hi, d)})" if ci else ""))


def b1(model, level, unit="meteorite", metric="accuracy", **k): return log(f"v9 B1 {model}|{level}|{unit}|{metric}", q9(B1.loc[(model, level, _u(unit))], metric, **k))
def b2(split, level="type", unit="image", images="mask444", metric="accuracy", **k): return log(f"v9 B2 {split}|{images}|{level}|{unit}|{metric}", q9(B2.loc[(split, images, level, _u(unit))], metric, **{"ci": False, **k}))
def b3(cond, level="type", unit="image", **k): return log(f"v9 B3 {cond}|{level}|{unit}", q9(B3.loc[(cond, level, _u(unit))], **{"ci": False, **k}))
def b4(model, level="type", unit="fb", metric="accuracy", **k): return log(f"v9 B4 {model}|{level}|{unit}|{metric}", q9(B4.loc[(model, level, _u(unit))], metric, **{"ci": False, **k}))
def b6(arm, level="type", unit="image", **k): return log(f"v9 B6 {arm}|{level}|{unit}", q9(B6.loc[({"A": "A fewer falls, all images", "B": "B more falls, fewer images each"}[arm], level, _u(unit))], **{"ci": False, **k}))
def b7(level, unit="meteorite", metric="accuracy", **k): return log(f"v9 B7 {level}|{unit}|{metric}", q9(B7.loc[(level, _u(unit))], metric, **{"ci": False, **k}))
def old3(model, level, unit="meteorite", metric="accuracy", **k): return log(f"Phase 1 {model}|{level}|{unit}|{metric}", q9(FBO3.loc[(model, level, _u(unit))], metric, **k))


def x9(comparison, level="type", unit="image", metric="accuracy", what="full", d=1):
    """v9 comparison: difference, unadjusted 95% interval, Holm P (bootstrap). what: full, diff, abs, ci, p, p2 (second test), short"""
    r = X9I.loc[(comparison, level, _u(unit), metric)]; k = 100 if metric == "accuracy" else 1; dd = d if k == 100 else 3; u = " points" if k == 100 else ""; df, lo, hi = r.difference * k, r.low_unadjusted * k, r.high_unadjusted * k
    t = {"full": f"{sgn(df, dd)}{u}, 95% CI {sgn(lo, dd)} to {sgn(hi, dd)}, {pval(r.p_holm)}", "short": f"{sgn(df, dd)}{u}, {pval(r.p_holm)}", "diff": sgn(df, dd), "abs": f"{abs(df):.{dd}f}", "ci": f"{sgn(lo, dd)} to {sgn(hi, dd)}", "p": pval(r.p_holm), "p2": pval(r.p_holm_alternative)}[what]
    return log(f"v9 cmp {comparison}|{level}|{unit}|{metric}|{what}", t)


def sel9(level, metric, model="Swin", weighting="meteorite", d=0, ci=False):
    r = SEL9.loc[(model, level, weighting, metric)]; return log(f"v9 selective {model}|{level}|{weighting}|{metric}", f"{r.value:.3f}" if metric == "aurc" else f"{p1(r.value, d)}%" + (f" ({rng(r.low, r.high, d)})" if ci else ""))


def with9(group, model="Swin", col="withheld", d=0): return log(f"v9 withheld {model}|{group}|{col}", f"{p1(BG9.loc[(model, 'group', group)][col], d)}%")
def err9(k, d=0): return log(f"v9 type errors {k}", f"{ERR9[k]:.{d}f}%")
def gap9(split, of, d=1): return log(f"v9 posthoc gap {split}|{of}", f"{p1(GAP9.loc[(split, of)].type_accuracy, d)}%")
def ill9(level, light, set_="same meteorites", model="Swin"): r = ILL9.loc[(model, level, set_, light)]; return log(f"v9 light {model}|{level}|{set_}|{light}", (r.accuracy * 100, r.low * 100, r.high * 100))
def rec9(t, model="swin", d=0): return log(f"v9 recall {model}|{t}", f"{p1(PT9.set_index('type').loc[t][f'recall_{model}'], d)}%")
def grp9(g, model="swin", d=0): return log(f"v9 group recall {model}|{g}", f"{p1(CN9[f'group_recall_{model}'][g], d)}%")
def lc9(frac, col="type_accuracy_fall-balanced_meteorite", d=1): return log(f"v9 learning curve {frac}|{col}", f"{p1(LCM.loc[frac][col], d)}%")
def sub9(which, comparison="C2 - C3", level="type"):
    r = SUB9.loc[({"reached": "test falls with a sibling meteorite in C2 training", "not": "test falls without a sibling meteorite in C2 training"}[which], level, comparison)]; return log(f"v9 posthoc exposure {which}|{comparison}|{level}", f"{sgn(r.difference*100)} points, 95% CI {sgn(r.low*100)} to {sgn(r.high*100)}")


def mo9(level, features, unit="meteorite", masks=None, d=0):
    """mask-only / file-only classifiers, mean of the three splits"""
    q = MO9[(MO9.level == level) & (MO9.unit == unit) & (MO9.features == features) & (MO9.source.str.startswith("v9_07")) & (MO9.split.astype(str).isin(["1", "2", "3"]))]; q = q if masks is None else q[q.masks == masks]; assert len(q) == 3, (level, features, unit, masks, len(q)); return log(f"v9 mask-only {masks}|{features}|{level}|{unit}", f"{p1(q.accuracy.mean(), d)}%")
