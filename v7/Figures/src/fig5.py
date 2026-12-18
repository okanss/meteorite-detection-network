"""Fig. 5: which groups and types are recognized, where the errors go, and what skipping uncertain meteorites gives. Whole-image Swin, three splits pooled."""
from common_fig import *
import re
X = pd.concat([D.pred(r)[0].assign(split=i) for i, r in enumerate(st.WHOLE)], ignore_index=True); M = D.M[D.M.subset == "min50"]; g = D.g
fig = plt.figure(figsize=(180 * MM, 172 * MM)); BL = mpl.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#c9dcf6", "#7fb0ec", BLUE, "#123f78"])
a = fig.add_axes([.155, .745, .225, .215]); panel(a, "a", -.60); C = pd.crosstab(X.true_coarse, X.pred_coarse).reindex(index=GROUPS, columns=GROUPS).fillna(0).values; P = C / C.sum(1, keepdims=True) * 100
a.imshow(P, cmap=BL, vmin=0, vmax=100, aspect="auto")
for i in range(5):
    for j in range(5): a.text(j, i, f"{P[i,j]:.0f}", ha="center", va="center", fontsize=6.8, color="white" if P[i, j] > 55 else INK)
a.set_xticks(range(5), [SHORT[x] for x in GROUPS], rotation=35, ha="right"); a.set_yticks(range(5), [f"{SHORT[x]} ({int(n)})" for x, n in zip(GROUPS, C.sum(1))]); a.set_xlabel("Predicted broad group"); a.set_ylabel("True broad group (images)"); a.tick_params(length=0); a.set_title("Share of images (%)", loc="left")
for s in a.spines.values(): s.set_visible(False)
order = []
for q in GROUPS: order += list(M[M.coarse_label == q].fine_label.value_counts().index)
b = fig.add_axes([.52, .475, .46, .485]); panel(b, "b", -.23); K = pd.crosstab(X.true_fine, X.pred_fine).reindex(index=order, columns=order).fillna(0).values; Q = K / K.sum(1, keepdims=True) * 100
h = b.imshow(Q, cmap=BL, vmin=0, vmax=100, aspect="auto"); b.set_xticks(range(32), [short(x) for x in order], rotation=90, fontsize=5.4); b.set_yticks(range(32), [short(x) for x in order], fontsize=5.4); b.tick_params(length=0); b.set_xlabel("Predicted type"); b.set_ylabel("True type"); n = 0
for q in GROUPS: k = sum(g[o] == q for o in order); b.add_patch(plt.Rectangle((n - .5, n - .5), k, k, fill=False, ec=ORANGE, lw=.9)); n += k
for s in b.spines.values(): s.set_edgecolor(LIGHT); s.set_visible(True)
cb = fig.colorbar(h, cax=fig.add_axes([.80, .972, .18, .009]), orientation="horizontal"); cb.set_ticks([0, 50, 100]); cb.ax.tick_params(length=0, labelsize=6, pad=1, top=True, labeltop=True, bottom=False, labelbottom=False); cb.outline.set_visible(False); b.set_title("Share of images (%)", loc="left")
c = fig.add_axes([.155, .405, .225, .20]); panel(c, "c", -.60); F = pd.concat([M[M[f"fall_disjoint_seed{s}"] == "train"].groupby("fine_label").fall_group_id.nunique() for s in range(3)], axis=1).mean(axis=1); rec = X.assign(ok=X.pred_fine == X.true_fine).groupby("true_fine").ok.mean() * 100
c.plot(F[rec.index], rec, "o", color=BLUE, ms=4.5, mec="white", mew=.6); c.set_xscale("log"); c.set_xlim(.8, 130); c.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); c.minorticks_off(); c.set_xlabel("Falls of the type in training"); c.set_ylabel("Images recognized (%)"); c.set_ylim(-4, 100); c.axhline(50, color=GRAY, lw=.6, ls=(0, (3, 2))); grid(c)
for t, (dx, dy, ha) in {"CM2 Chondrite": (5, 0, "left"), "Ureilite": (-5, 0, "right"), "L6 Chondrite": (-4, 4, "right"), "CM1 Chondrite": (5, 1, "left"), "Aubrite": (5, 0, "left"), "CO3.05 Chondrite": (5, -1, "left")}.items(): c.annotate(short(t), (F[t], rec[t]), (dx, dy), textcoords="offset points", fontsize=6, ha=ha, va="center", color=INK2)


def fam(t):
    r = re.match(r"(LL|L|H|CM|CO|CV|CR|CK)", t); return (g[t], r.group(1)) if r and g[t] in ("Ordinary Chondrites", "Carbonaceous Chondrites") else (g[t], t)


er = X[X.pred_fine != X.true_fine]; N = len(er); HED = {t for t in g if t.startswith("Eucrite")} | {"Howardite", "Diogenite"}; cat = []
for t, p in zip(er.true_fine, er.pred_fine):
    if g[t] != g[p]: cat.append("Different broad group")
    elif fam(t) == fam(p): cat.append("Same chemical group, other petrologic type")
    elif g[t] == "Carbonaceous Chondrites": cat.append("Other carbonaceous chemical group")
    elif g[t] == "Ordinary Chondrites": cat.append("H, L and LL exchanged")
    elif t in HED and p in HED: cat.append("Among howardites, eucrites, diogenites")
    else: cat.append("Other error within the broad group")
v = pd.Series(cat).value_counts(); v.rename("images").to_csv(AN / "reliability/type_error_categories.csv"); ORD = ["Same chemical group, other petrologic type", "Other carbonaceous chemical group", "Among howardites, eucrites, diogenites", "H, L and LL exchanged", "Other error within the broad group", "Different broad group"]
d = fig.add_axes([.31, .085, .20, .20]); panel(d, "d", -1.37); y = np.arange(6)[::-1]; d.barh(y, [v[o] / N * 100 for o in ORD], .66, color=[BLUE] * 5 + [ORANGE]); d.set_yticks(y, ORD); d.tick_params(axis="y", length=0); d.set_xlabel(f"Share of the {N:,} wrong type answers (%)"); d.set_xlim(0, 38); grid(d, "x")
for k, o in zip(y, ORD): d.text(v[o] / N * 100 + .8, k, f"{v[o]/N*100:.0f}", va="center", fontsize=6.5)
f = fig.add_axes([.645, .085, .29, .20]); panel(f, "e", -.19)
for lev, col, nm in (("coarse", BLUE, "Broad\ngroup"), ("fine", ORANGE, "Type")):
    G = np.linspace(.05, 1, 96); L = []
    for s, r in enumerate(st.WHOLE):
        zt, zv = (np.load(RUNS / r / f"{q}_logits.npz", allow_pickle=True) for q in ("test", "val")); Tm = ev.fit_temperature(zv[f"{lev}_logit_mean"], zv[f"true_{lev}"]); mt = pd.Series([D.M.meteorite_id[i] for i in zt["image_id"]]).values
        P_ = pd.DataFrame(ev.softmax(zt[f"{lev}_logit_mean"] / Tm)).groupby(mt).mean(); yy = pd.Series(zt[f"true_{lev}"]).groupby(mt).first(); cov, _, acc, _ = ev.risk_coverage(P_.values.max(1), P_.values.argmax(1) == yy.values); L.append(np.interp(G, cov, acc)); f.plot(G * 100, L[-1] * 100, color=col, lw=.5, alpha=.45)
    f.plot(G * 100, np.mean(L, 0) * 100, color=col, lw=1.8); f.text(101.5, np.mean(L, 0)[-1] * 100, nm, color=INK, fontsize=6.8, va="center")
S = pd.read_csv(AN / "reliability/selective_classification.csv"); S = S[(S.model == "Swin, whole image") & (S.level == "coarse")]; cx, cy = S.coverage_at_target.mean() * 100, S.accuracy_at_target.mean() * 100; f.plot(cx, cy, "o", color="white", mec=INK, mew=1, ms=5); f.annotate(f"Validation threshold:\n{cx:.0f}% answered, {cy:.0f}% correct", (cx, cy), (83, 80), fontsize=6.2, ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=.5, color=INK2))
f.set_xlabel("Meteorites answered, most certain first (%)"); f.set_ylabel("Correct (%)"); f.set_ylim(40, 102); f.set_xlim(5, 100); grid(f)
save(fig, "Fig5_errors")
