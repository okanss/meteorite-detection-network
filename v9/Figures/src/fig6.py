"""Fig. 6 (v9) and the supplementary 32-type matrix: errors of the principal Swin model on unseen falls (B1: 3 fall-disjoint splits x 3 seeds, labels covered) and
selective classification (v9_Selective_*.csv; temperature and operating point from validation only)."""
from common_v9 import *
import re
M = pd.read_csv(V7 / "Split_Manifest.csv", dtype=str, keep_default_na=False).set_index("image_id"); g = dict(zip(M.fine_label, M.coarse_label)); N32 = M[M.subset == "min50"]


def preds(cfg):
    P = [pd.read_csv(RUNS / f"B1_{cfg}_s{s}_seed{x}/test_predictions.csv").assign(split=s, seed=x) for s in (1, 2, 3) for x in (42, 43, 44)]
    return pd.concat(P, ignore_index=True).rename(columns=lambda c: c.replace("_label", ""))


X, Xb = preds("swin"), preds("bal"); T1 = pd.read_csv(SA / "v9_B1_Principal_Results.csv").query("model == 'swin' and summary == 'three-split mean' and unit == 'image'").set_index("level").accuracy
for lev, k in (("fine", "type"), ("coarse", "group")): assert abs(X.assign(ok=X[f"true_{lev}"] == X[f"pred_{lev}"]).groupby(["split", "seed"]).ok.mean().mean() - T1[k]) < 1e-6      # same answers as the result table
BL = mpl.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#c9dcf6", "#7fb0ec", BLUE, "#123f78"]); F = Fig(180, 177)
F.letter(4, 6, "a", "Broad groups, share of images (%)"); a = F.ax(33, 10, 44, 38); C = pd.crosstab(X.true_coarse, X.pred_coarse).reindex(index=GROUPS, columns=GROUPS).fillna(0).values; P = C / C.sum(1, keepdims=True) * 100; a.imshow(P, cmap=BL, vmin=0, vmax=100, aspect="auto")
for i in range(5):
    for j in range(5): a.text(j, i, f"{P[i,j]:.0f}", ha="center", va="center", fontsize=6.8, color="white" if P[i, j] > 55 else INK)
a.set_xticks(range(5), [SHORT[x] for x in GROUPS], rotation=30, ha="right"); a.set_yticks(range(5), [f"{SHORT[x]} ({n/3:,.0f})" for x, n in zip(GROUPS, C.sum(1))]); a.set_xlabel("Predicted", labelpad=1); a.tick_params(length=0)
for s in a.spines.values(): s.set_visible(False)


def fam(t):
    r = re.match(r"(LL|L|H|CM|CO|CV|CR|CK)", t); return (g[t], r.group(1)) if r and g[t] in ("Ordinary Chondrites", "Carbonaceous Chondrites") else (g[t], t)


HED = {t for t in g if t.startswith("Eucrite")} | {"Howardite", "Diogenite"}


def cat(t, p):
    if g[t] != g[p]: return "Different broad group"
    if fam(t) == fam(p): return "Same chemical group, other petrologic type"
    if g[t] == "Carbonaceous Chondrites": return "Other carbonaceous chemical group"
    if g[t] == "Ordinary Chondrites": return "H, L and LL exchanged"
    return "Among howardites, eucrites, diogenites" if t in HED and p in HED else "Other error within the broad group"


er = X[X.pred_fine != X.true_fine]; cs = pd.Series([cat(t, p) for t, p in zip(er.true_fine, er.pred_fine)], index=er.index); ORD = ["Same chemical group, other petrologic type", "Other carbonaceous chemical group", "Among howardites, eucrites, diogenites", "H, L and LL exchanged", "Other error within the broad group", "Different broad group"]
v = cs.value_counts() / len(er) * 100; per = cs.groupby([er.split, er.seed]).value_counts(normalize=True).unstack().fillna(0) * 100; pd.DataFrame({"share_of_wrong_type_answers": v, "min_run": per.min(), "max_run": per.max()}).reindex(ORD).round(3).to_csv(SA / "v9_Type_Error_Categories.csv", index_label="category")
F.letter(88, 6, "b", "Where wrong type answers go"); d = F.ax(140, 12, 34, 38); y = np.arange(6)[::-1]; d.barh(y, [v[o] for o in ORD], .66, color=[BLUE] * 5 + [ORANGE]); d.set_yticks(y, ORD); d.tick_params(axis="y", length=0); d.set_xlabel("Share of wrong type answers (%)"); d.set_xlim(0, 42); grid(d, "x")
for k, o in zip(y, ORD): d.plot(per[o], [k] * len(per), "|", color=INK, ms=4, mew=.5, alpha=.6); d.text(per[o].max() + 1.2, k, f"{v[o]:.0f}", va="center", fontsize=6.5)
# ---------------------------------------------------------------- c recall by training falls
nf = pd.concat([N32[N32[f"fall_disjoint_seed{s}"] == "train"].groupby("fine_label").fall_group_id.nunique() for s in range(3)], axis=1).mean(axis=1); rc = {k: q.assign(ok=q.pred_fine == q.true_fine).groupby("true_fine").ok.mean() * 100 for k, q in (("swin", X), ("bal", Xb))}
F.letter(4, 68, "c", "Types, by falls in training"); c = F.ax(14, 76, 44, 40)
for t in rc["swin"].index: c.plot([nf[t]] * 2, [rc["swin"][t], rc["bal"][t]], color=LIGHT, lw=.8, zorder=1)
c.plot(nf[rc["swin"].index], rc["swin"], "o", color=ORANGE, ms=4.2, mec="white", mew=.5, label="Swin"); c.plot(nf[rc["bal"].index], rc["bal"], "o", color="none", ms=3.6, mec=INK2, mew=.7, label="Swin, balanced"); c.set_xscale("log"); c.set_xlim(.8, 110); c.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"]); c.minorticks_off(); c.set_ylim(-4, 104); c.set_yticks(range(0, 101, 25)); c.set_xlabel("Training falls of the type"); c.set_ylabel("Images recognized (%)", labelpad=2); grid(c); c.legend(loc="lower left", bbox_to_anchor=(0, .985), ncol=2, handletextpad=.1, columnspacing=.8, borderaxespad=0)
for t, dx, ha in (("CM2 Chondrite", 5, "left"), ("Ureilite", -5, "right")): c.annotate(short(t), (nf[t], rc["swin"][t]), (dx, 0), textcoords="offset points", fontsize=6, ha=ha, va="center", color=INK2)
# ---------------------------------------------------------------- d, e selective classification
S = pd.read_csv(SA / "v9_Selective_Curves.csv"); S = S[S.weighting == "meteorite"]; O = pd.read_csv(SA / "v9_Selective_Results.csv"); O = O[O.weighting == "meteorite"].set_index(["model", "level", "metric"]); F.letter(64, 68, "d", "Accuracy–coverage, Swin"); f = F.ax(74, 76, 40, 40)
for lev in ("group", "type"):
    q = S[(S.model == "Swin") & (S.level == lev)]; f.fill_between(q.coverage * 100, q.low * 100, q.high * 100, color=COL[lev], alpha=.18, lw=0); f.plot(q.coverage * 100, q.accuracy * 100, color=COL[lev], lw=1.6); cx, cy = (O.loc[("Swin", lev, f"{k}_at_operating_point")] for k in ("coverage", "accuracy"))
    f.errorbar(cx.value * 100, cy.value * 100, xerr=[[100 * (cx.value - cx.low)], [100 * (cx.high - cx.value)]], yerr=[[100 * (cy.value - cy.low)], [100 * (cy.high - cy.value)]], **E); f.plot(cx.value * 100, cy.value * 100, "o", color="white", mec=INK, mew=1, ms=4.6, zorder=5)
    f.text(*{"group": (50, 87), "type": (8, 57)}[lev], f"{lev.capitalize()}:\n{cx.value*100:.0f}% answered,\n{cy.value*100:.0f}% correct", fontsize=6.2, va="center", color=INK)
f.set_xlim(5, 100); f.set_ylim(40, 102); f.set_xlabel("Meteorites answered (%)"); f.set_ylabel("Correct (%)", labelpad=2); grid(f)
F.letter(122, 68, "e", "Risk–coverage, broad group"); e = F.ax(132, 76, 42, 40)
for mdl, c_, ls in (("Swin", BLUE, "-"), ("balanced Swin", INK2, (0, (4, 1.5)))):
    q = S[(S.model == mdl) & (S.level == "group")]; e.fill_between(q.coverage * 100, q.risk_low * 100, q.risk_high * 100, color=c_, alpha=.14, lw=0); r = O.loc[(mdl, "group", "aurc")]; e.plot(q.coverage * 100, q.risk * 100, color=c_, lw=1.4, ls=ls, label=f"{'Swin' if mdl == 'Swin' else 'Swin, balanced'}: area {r.value:.3f} ({r.low:.3f}–{r.high:.3f})"); cx, cy = (O.loc[(mdl, "group", f"{k}_at_operating_point")] for k in ("coverage", "accuracy")); e.plot(cx.value * 100, 100 - cy.value * 100, "o", color="white", mec=c_, mew=1, ms=4.6, zorder=5)
e.set_xlim(5, 100); e.set_ylim(0, 20); e.set_yticks(range(0, 21, 5)); e.set_xlabel("Meteorites answered (%)"); e.set_ylabel("Wrong among answered (%)", labelpad=2); grid(e); e.legend(loc="lower left", bbox_to_anchor=(-.02, .985), fontsize=6, labelspacing=.25, handlelength=1.8, borderaxespad=0)
# ---------------------------------------------------------------- f withheld per group
B = pd.read_csv(SA / "v9_Selective_By_Group.csv"); B = B[B.level == "group"].set_index(["model", "true_broad_group"]); F.letter(4, 130, "f", "What the operating point withholds, by true broad group"); a1, a2 = F.ax(40, 138, 56, 26), F.ax(112, 138, 56, 26)
for i, q in enumerate(GROUPS):
    for k, (mdl, c_, al) in enumerate((("Swin", BLUE, 1), ("balanced Swin", GRAY, 1))):
        r = B.loc[(mdl, q)]; y = -i - (k - .5) * .38; nm = {"Swin": "Swin", "balanced Swin": "Swin, balanced"}[mdl]; a1.barh(y, r.withheld * 100, .34, color=c_, label=nm if i == 0 else None); a1.errorbar(r.withheld * 100, y, xerr=[[100 * (r.withheld - r.withheld_low)], [100 * (r.withheld_high - r.withheld)]], **{**E, "capsize": 1.2}); a1.text(r.withheld_high * 100 + 1.5, y, f"{r.withheld*100:.0f}", fontsize=6, va="center")
        a2.plot([r.accuracy_all * 100, r.accuracy_answered * 100], [y, y], color=c_, lw=1.2, alpha=.5, zorder=1); a2.plot(r.accuracy_all * 100, y, "o", color="white", mec=c_, mew=1, ms=3.8); a2.plot(r.accuracy_answered * 100, y, "o", color=c_, mec="white", mew=.5, ms=4.6)
n = {q: B.loc[("Swin", q)].meteorites_mean_per_seed for q in GROUPS}; a1.set_yticks([-i for i in range(5)], [f"{SHORT[q]} ({n[q]:.0f})" for q in GROUPS]); a2.set_yticks([-i for i in range(5)], []); a1.set_xlim(0, 105); a2.set_xlim(40, 102); a1.set_xlabel("Meteorites withheld (%)"); a2.set_xlabel("Group accuracy (%)")
for z in (a1, a2): z.tick_params(axis="y", length=0); z.set_ylim(-4.55, .55); grid(z, "x")
a1.legend(loc="lower left", bbox_to_anchor=(0, .985), ncol=2, handlelength=1, columnspacing=1, borderaxespad=0); a2.legend([plt.Line2D([], [], marker="o", color="white", mec=INK2, mew=1, ms=3.8, lw=0), plt.Line2D([], [], marker="o", color=INK2, mec="white", ms=4.6, lw=0)], ["All meteorites", "Answered only"], loc="lower left", bbox_to_anchor=(0, .985), ncol=2, columnspacing=1, handletextpad=.1, borderaxespad=0)
F.save("Fig6_errors_selective")
# ================================================================ supplementary: 32 x 32
order = [t for q in GROUPS for t in N32[N32.coarse_label == q].fine_label.value_counts().index]; K = pd.crosstab(X.true_fine, X.pred_fine).reindex(index=order, columns=order).fillna(0).values; Q = K / K.sum(1, keepdims=True) * 100; Z = Fig(180, 176); b = Z.ax(36, 10, 140, 138); h = b.imshow(Q, cmap=BL, vmin=0, vmax=100, aspect="auto")
for i in range(32):
    for j in range(32):
        if Q[i, j] >= 5: b.text(j, i, f"{Q[i,j]:.0f}", ha="center", va="center", fontsize=5, color="white" if Q[i, j] > 55 else INK)
b.set_xticks(range(32), [short(x) for x in order], rotation=90, fontsize=6); b.set_yticks(range(32), [f"{short(x)} ({n/3:.0f})" for x, n in zip(order, K.sum(1))], fontsize=6); b.tick_params(length=0); b.set_xlabel("Predicted type"); b.set_ylabel("True type (test images in three splits)"); b.set_title("Share of the type's images (%); values of 5 or more are printed", loc="left", fontsize=7); n = 0
for q in GROUPS: k = sum(g[o] == q for o in order); b.add_patch(plt.Rectangle((n - .5, n - .5), k, k, fill=False, ec=ORANGE, lw=.9)); n += k
for s in b.spines.values(): s.set_edgecolor(LIGHT); s.set_visible(True)
Z.save("FigS_type_confusion")
