"""Figures of the article and the supplementary material, drawn only from files in results/ (and, for the worked example
of the saturation figure, from an exact computation on a small law defined below). Writes PDF files to results/figures/.
The schematic figures (observation model, whole-report geometry, testbed architectures) are drawn in TikZ in the
manuscript source. Usage (from the repository root): python3 -W ignore tools/paper_figures.py"""
import glob, json, os, sys
from fractions import Fraction as F
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_blind_saturation import dsat_aware, dsat_blind  # noqa: E402

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
# Okabe-Ito palette (colour-blind safe); every series also has its own marker, line style or hatch for grey-scale print
C = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9",
         yellow="#F0E442", black="#000000", grey="#7f7f7f")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "lines.linewidth": 1.3, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("written", f"{OUT}/{name}.pdf")


def dpos(Ds):
    """position of a cap on the axis: log2(D+1), so 0,1,3,7,15 are equally spaced and 4->8 is not drawn like 3->4."""
    return np.log2(np.asarray(Ds, float) + 1)


# ------------------------------------------------------------------ saturation and mechanism information
def value_one_type(p, D, label_aware):
    """exact finite-cap minimax value for one report type (interior point); p: 2 x (M+1) masses."""
    import cvxpy as cp
    M = p.shape[1] - 1; x = cp.Variable((D + 1) * M + 1); terms = []
    for u in range(M + 1):
        I = [0] if u == 0 else list(range(u, (D + 1) * u + 1))
        if p[:, u].sum() == 0:
            continue
        if label_aware:
            terms.append(p[0, u] * cp.max(cp.square(x[I])) + p[1, u] * cp.max(cp.square(1 - x[I])))
        else:
            terms.append(cp.max(cp.hstack([p[0, u] * cp.square(x[a]) + p[1, u] * cp.square(1 - x[a]) for a in I])))
    pr = cp.Problem(cp.Minimize(cp.sum(cp.hstack(terms))), [x >= 0, x <= 1]); pr.solve(solver="CLARABEL")
    return pr.value


def bayes(p):
    return float(sum(a * b / (a + b) for a, b in zip(p[0], p[1]) if a + b > 0))


def fig_saturation():
    M = 8
    p = np.zeros((2, M + 1))
    p[0, [0, 1, 2, 3]] = [0.20, 0.15, 0.10, 0.05]
    p[1, [0, 2, 4, 8]] = [0.05, 0.15, 0.15, 0.15]
    mu = [{u: F(round(p[y, u] * 100), round(p[y, 1:].sum() * 100)) for u in range(1, M + 1) if p[y, u] > 0} for y in (0, 1)]
    da, du = dsat_aware(*mu), dsat_blind(*mu)
    Ds = list(range(0, M))
    va = [value_one_type(p, D, True) for D in Ds]; vu = [value_one_type(p, D, False) for D in Ds]
    pres = np.array([[p[0, 0], p[0, 1:].sum()], [p[1, 0], p[1, 1:].sum()]])
    rbu, rbp = bayes(p), bayes(pres)
    f = pd.read_csv("results/label_blind/folds.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    a = ax[0]
    a.axhspan(rbu, rbp, color=C["grey"], alpha=0.07, lw=0)
    a.axhline(rbp, color=C["black"], ls="--", lw=0.9, label=r"$R_{\mathrm{B}}(P)$, presence")
    a.axhline(rbu, color=C["black"], ls=":", lw=0.9, label=r"$R_{\mathrm{B}}(U)$, unique counts")
    a.plot(Ds, va, "-o", ms=4, color=C["orange"], label=r"label-aware class $\Delta_D$")
    a.plot(Ds, vu, "--s", ms=4, color=C["blue"], label=r"count-only class $\Delta_D^U$")
    for d, col, lab in ((da, "#A35F00", r"$D_{\mathrm{sat}}=%d$" % da), (du, "#004E7A", r"$D_{\mathrm{sat}}^U=%d$" % du)):
        a.annotate(lab, (d, rbp), xytext=(d, rbp + 0.025), ha="center", fontsize=7.5, color=col,
                   arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
    a.annotate("", xy=(1, va[1]), xytext=(1, rbp), arrowprops=dict(arrowstyle="<->", color=C["green"], lw=0.9))
    a.annotate("guaranteed value of counts\nat $D=1$: $R_{\\mathrm{B}}(P)-R^*_1$", xy=(1.05, (va[1] + rbp) / 2), xytext=(2.6, 0.14),
               fontsize=7, color="#006B4F", arrowprops=dict(arrowstyle="->", color=C["green"], lw=0.7))
    a.set_ylim(rbu - 0.02, rbp + 0.04); a.set_xticks(Ds)
    a.set_xlabel("copy cap $D$"); a.set_ylabel(r"minimax Brier risk $R^*$")
    a.legend(loc="upper center", bbox_to_anchor=(0.55, -0.24), ncol=2, frameon=False, fontsize=6.5)
    a.set_title("(a) worked example, $M=8$", loc="left")
    b = ax[1]
    pairs = f.groupby(["D_sat_aware", "D_sat_countonly"]).size().reset_index(name="n")
    b.scatter(pairs.D_sat_aware, pairs.D_sat_countonly, s=10 + 14 * pairs.n, color=C["blue"], alpha=0.55, lw=0.4, edgecolor="white")
    m = 21; b.plot([0, m], [0, m], color=C["black"], lw=0.8)
    b.set_xlim(-0.8, m); b.set_ylim(-0.8, m); b.set_aspect("equal")
    for coll in b.collections:
        coll.set_clip_on(False)
    b.set_xlabel(r"$D_{\mathrm{sat}}$ (label-aware)"); b.set_ylabel(r"$D_{\mathrm{sat}}^U$ (count-only)")
    for n in (1, 4):
        b.scatter([], [], s=10 + 14 * n, color=C["blue"], alpha=0.55, label=f"{n} fold" + ("s" if n > 1 else ""))
    b.legend(frameon=False, loc="lower right", fontsize=6.5, handletextpad=0.2)
    b.set_title("(b) 108 testbed training laws", loc="left")
    c = ax[2]
    diff = (f.D_sat_countonly - f.D_sat_aware).astype(int)
    vals = np.arange(0, diff.max() + 1); cnt = [int((diff == v).sum()) for v in vals]
    c.bar(vals, cnt, width=0.75, color=C["blue"])
    med = float(diff[diff > 0].median())
    c.axvline(med, color=C["red"], ls="--", lw=0.9); c.text(med + 0.2, max(cnt) * 0.6, f"median of the\n{int((diff > 0).sum())} larger: {med:g}", fontsize=6.5, color=C["red"])
    c.set_xticks(vals); c.set_xlabel(r"$D_{\mathrm{sat}}^U-D_{\mathrm{sat}}$"); c.set_ylabel("folds")
    c.set_title(f"(c) equal in {int((diff == 0).sum())} of {len(diff)} folds", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_saturation")
    json.dump(dict(M=M, D_sat=da, D_sat_U=du, RB_U=rbu, RB_P=rbp, label_aware=va, count_only=vu),
              open(f"{OUT}/fig_saturation_values.json", "w"), indent=1)


# ------------------------------------------------------------------ Proposition 8: gap, bound and tolerance caps
def fig_gap_bound():
    q = pd.concat([pd.read_csv(x).assign(cfg=int(x[-5])) for x in sorted(glob.glob("results/whole_report/out/quant_gap_cfg*.csv"))])
    pos = q[q.G_f > 0]
    t = pd.read_csv("results/whole_report/out/tolerance_caps.csv").sort_values("eps")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    a = ax[0]
    tight = pos.tight.astype(str).str.lower() == "true"
    a.scatter(pos.UB_f[~tight], pos.G_f[~tight], s=7, color=C["blue"], alpha=0.5, lw=0, label=f"$G_D<B_D$ ({int((~tight).sum())})")
    a.scatter(pos.UB_f[tight], pos.G_f[tight], s=11, marker="^", color=C["red"], alpha=0.8, lw=0, label=f"$G_D=B_D$ ({int(tight.sum())})")
    m = pos.UB_f.max() * 1.05; a.plot([0, m], [0, m], color=C["black"], lw=0.8)
    a.set_xlim(0, m); a.set_ylim(0, m); a.set_aspect("equal")
    a.set_xlabel(r"bound $B_D$"); a.set_ylabel(r"exact gap $G_D=R^*_\infty-R^*_D$")
    a.legend(frameon=False, loc="upper left", fontsize=6.5)
    a.set_title(f"(a) {len(pos)} positive gaps of {len(q)} cases", loc="left")
    # (b) worked law: exact gap and bound against D, tolerance 0.02
    z = q[(q.cfg == 3) & (q.trial == 4)].sort_values("D"); eps = 0.02
    de, dc = int(z[z.G_f <= eps].D.min()), int(z[z.UB_f <= eps].D.min())
    b = ax[1]
    b.step(z.D, z.UB_f, where="post", color=C["blue"], label=r"bound $B_D$"); b.plot(z.D, z.UB_f, "s", ms=3.5, color=C["blue"])
    b.step(z.D, z.G_f, where="post", color=C["green"], ls="--", label=r"exact gap $G_D$"); b.plot(z.D, z.G_f, "o", ms=3.5, color=C["green"])
    b.axvspan(de, dc, color=C["sky"], alpha=0.15, lw=0)
    b.text((de + dc) / 2, 0.075, "price of\nthe bound", ha="center", fontsize=6.8, color="#004E7A")
    b.axhline(eps, color=C["orange"], ls=":", lw=1); b.text(3.05, eps + 0.003, r"$\varepsilon=0.02$", ha="left", fontsize=7, color=C["orange"])
    for d, lab, col, y in ((de, r"$D_\varepsilon^{\mathrm{exact}}$", C["green"], 0.115), (dc, r"$D_\varepsilon^{\mathrm{cert}}$", C["blue"], 0.115)):
        b.axvline(d, color=col, lw=0.7, ls="-."); b.text(d - 0.05, y, f"{lab}$={d}$", fontsize=8, color=col, ha="right", bbox=dict(fc="white", ec="none", pad=0.6))
    b.set_xticks(z.D); b.set_xlabel("copy cap $D$"); b.set_ylabel("Brier risk difference")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.5)
    b.set_title("(b) one law ($K=2$, $M=4$)", loc="left")
    c = ax[2]
    x = np.arange(len(t)); n = t.laws.values
    parts = [(t.equal / n, "equal", C["green"], ""), (t.larger_by_1 / n, "cert. +1", C["sky"], "//"),
             (t.larger_by_2plus / n, "cert. +2 or +3", C["red"], "xx")]
    bottom = np.zeros(len(t))
    for v, lab, col, h in parts:
        c.bar(x, v, bottom=bottom, color=col, hatch=h, edgecolor="white", lw=0.4, label=lab, width=0.65); bottom += v
    for i, v in enumerate(t.equal / n):
        c.text(i, v / 2, f"{100 * v:.0f}%", ha="center", va="center", fontsize=7)
    c.set_xticks(x); c.set_xticklabels([f"{e:g}" for e in t.eps]); c.set_xlabel(r"tolerance $\varepsilon$")
    c.set_ylabel("share of 315 laws"); c.set_ylim(0, 1)
    c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.5, columnspacing=0.7, handlelength=1.2)
    c.set_title(r"(c) $D_\varepsilon^{\mathrm{exact}}$ vs $D_\varepsilon^{\mathrm{cert}}$", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_gap_bound")


# ------------------------------------------------------------------ minimax risk against the cap: training and held out
def fig_copycap():
    s = pd.read_csv("results/finite_cap/summary.csv")
    ds = list(dict.fromkeys(s.dataset)); tasks = ["amf_stall", "ausf_stall", "net_delay"]
    sty = dict(zip(ds, [(C["blue"], "o", "-"), (C["orange"], "s", "--"), (C["green"], "^", "-."), (C["purple"], "D", ":")]))
    names = {"R11-control": "R11, no load", "R11-loaded": "R11, load"}
    titles = {"amf_stall": "AMF stall", "ausf_stall": "AUSF stall", "net_delay": "network delay"}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey="row", sharex=True)
    for j, t in enumerate(tasks):
        for k in ds:
            z = s[(s.dataset == k) & (s.task == t)].sort_values("D")
            if z.empty:
                continue
            col, mk, ls = sty[k]
            axs[0, j].plot(dpos(z.D), z.R_star, ls=ls, marker=mk, ms=3.5, color=col, label=names.get(k, k))
            axs[1, j].plot(dpos(z.D), z.W_minimax, ls=ls, marker=mk, ms=3.5, color=col)
            axs[1, j].axhline(z.presence_test.iloc[0], color=col, lw=1.0, ls=(0, (2, 1.5)))
        axs[0, j].set_title(f"({'abc'[j]}) {titles[t]}, training law", loc="left")
        axs[1, j].set_title(f"({'def'[j]}) {titles[t]}, held out", loc="left")
        for i in (0, 1):
            axs[i, j].grid(alpha=0.25, lw=0.5)
        Ds = sorted(s.D.unique()); axs[1, j].set_xticks(dpos(Ds)); axs[1, j].set_xticklabels([str(int(v)) for v in Ds])
        axs[1, j].set_xlabel(r"copy cap $D$ (axis $\log_2(D+1)$)")
    axs[0, 0].set_ylabel(r"minimax risk $R^*_D$")
    axs[1, 0].set_ylabel("held-out worst case")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=C["grey"], lw=1.0, ls=(0, (2, 1.5)))); l.append("presence rule, held out (campaign colour)")
    fig.legend(h, l, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    save(fig, "fig_copycap")


# ------------------------------------------------------------------ broker redelivery
RULES = [("presence", "presence"), ("count_table", "count table"), ("count_gbdt", "count GBDT"),
         ("clipped_count", "clipped counts"), ("log_count", "log counts"), ("minimax", "plug-in minimax"),
         ("weighted", "weighted")]
RSTY = {"presence": (C["grey"], "o"), "count_table": (C["orange"], "s"), "count_gbdt": (C["purple"], "^"),
        "clipped_count": (C["sky"], "v"), "log_count": (C["green"], "D"), "minimax": (C["blue"], "P"), "weighted": (C["red"], "X")}


OFFS = {("r10", "clipped_count"): (-5, -8), ("r10", "count_table"): (5, 1), ("r10", "presence"): (4, -9),
        ("r10", "minimax"): (-5, -8), ("r10", "weighted"): (5, -2), ("r10", "log_count"): (-5, 3),
        ("r6", "count_gbdt"): (5, 1), ("r6", "clipped_count"): (-5, 2), ("r6", "weighted"): (5, -6), ("r6", "log_count"): (5, 1),
        ("r6", "minimax"): (5, 1), ("r6", "presence"): (5, -3)}


def fig_redelivery():
    r = pd.read_csv("results/redelivery_corrected/B/robust_risk.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), gridspec_kw=dict(height_ratios=[1, 1.05]))
    for j, (ds, name) in enumerate((("r10", "R10"), ("r6", "R6"))):
        z = r[r.dataset == ds].set_index("rule")
        ax = axs[0, j]; x = np.arange(len(RULES)); w = 0.26
        for i, (col, lab, c, h) in enumerate((("worst_observed", "worst observed (S1, S2, S3a, S4)", C["grey"], ""),
                                               ("count_only_D2", "count-only worst case, $D=2$", C["sky"], "//"),
                                               ("label_aware_D2", "label-aware worst case, $D=2$", C["blue"], ""))):
            ax.bar(x + (i - 1) * w, [z.loc[k, col] for k, _ in RULES], w, color=c, hatch=h, edgecolor="white", lw=0.4, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in RULES], rotation=30, ha="right"); ax.set_ylim(0, 0.2)
        ax.set_title(f"({'ab'[j]}) {name}: observed and model worst case", loc="left"); ax.grid(axis="y", alpha=0.25, lw=0.5)
        b = axs[1, j]
        for k, lab in RULES:
            col, mk = RSTY[k]
            b.scatter(z.loc[k, "worst_observed"], z.loc[k, "label_aware_D2"], s=30, marker=mk, color=col, zorder=3)
            off = OFFS.get((ds, k), (4, 2))
            b.annotate(lab, (z.loc[k, "worst_observed"], z.loc[k, "label_aware_D2"]), xytext=off, textcoords="offset points", fontsize=6.5,
                       ha="right" if off[0] < 0 else "left")
        x0, x1 = z.worst_observed.min() - 0.006, z.worst_observed.max() + 0.012
        y0, y1 = z.label_aware_D2.min() - 0.008, z.label_aware_D2.max() + 0.01
        lo, hi = min(x0, y0), max(x1, y1); b.plot([lo, hi], [lo, hi], color=C["black"], lw=0.6, ls=":")
        b.set_xlim(x0, x1); b.set_ylim(y0, y1)
        b.set_xlabel("worst observed Brier score (S1, S2, S3a, S4)"); b.set_ylabel("label-aware worst case, $D=2$")
        b.set_title(f"({'cd'[j]}) {name}: lower left is better on both", loc="left"); b.grid(alpha=0.25, lw=0.5)
    axs[0, 0].set_ylabel("Brier risk")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig_redelivery")


# ------------------------------------------------------------------ Supplementary figures
def fig_wholereport():
    """K=2 whole-report experiment, test runs main5-8 (results/multitype/main)."""
    base = "results/multitype/main"
    m = pd.read_csv(f"{base}/model_worst_case.csv"); o = pd.read_csv(f"{base}/observed.csv")
    h = pd.read_csv(f"{base}/hypotheses.csv"); c = pd.read_csv(f"{base}/channels.csv")
    R = [("minimax_whole_D", "whole-report minimax, $D=2$", C["blue"], "o"),
         ("count_table", "count table", C["orange"], "s"),
         ("logistic_log", "logistic, log counts", C["green"], "D"),
         ("logistic_clip", "logistic, clipped counts", C["purple"], "^"),
         ("minimax_coord_D", "coordinate-wise minimax, $D=2$", C["grey"], "v"),
         ("coordinate_presence", "coordinate presence", C["black"], "x")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8))
    a = axs[0]; Ds = sorted(m.D.unique()); xs = dpos(Ds)
    for k, lab, col, mk in R:
        z = m[m.rule == k].groupby("D").wc_label.mean().reindex(Ds)
        a.plot(xs, z.values, marker=mk, ms=3.5, lw=1.1, color=col, label=lab)
    pp = h.pattern_presence_deployed.mean()
    a.axhline(pp, color=C["red"], lw=1.0, ls="--", label="pattern presence (copy-invariant)")
    a.set_xticks(xs); a.set_xticklabels([str(d) for d in Ds]); a.set_xlabel("copy cap $D$")
    a.set_ylabel("label-aware worst case"); a.set_title("(a) model worst case, held-out law", loc="left")
    a.grid(alpha=0.25, lw=0.5); a.set_ylim(0, 0.37)
    b = axs[1]; regs = ["S0", "S1", "S2", "S3", "S4", "S5"]
    for k, lab, col, mk in R:
        z = o[(o.rule == k) & o.regime.isin(regs)].groupby("regime").brier_conforming.mean().reindex(regs)
        b.plot(range(len(regs)), z.values, marker=mk, ms=3.5, lw=1.1, color=col)
    b.axhline(pp, color=C["red"], lw=1.0, ls="--")
    b.set_xticks(range(len(regs))); b.set_xticklabels(regs); b.set_xlabel("broker regime ($D=2$)")
    b.set_ylabel("observed Brier score"); b.set_title("(b) observed under real redelivery", loc="left")
    b.grid(alpha=0.25, lw=0.5); b.set_ylim(0, 0.23)
    d = axs[2]; g = c.groupby("channel")[["oracle_robust_risk", "aggregate_bits"]].mean()
    lab = {"coordinate presence": ("coordinate presence", (5, -3)), "pattern presence": ("pattern presence", (5, -9)),
           "marginal counts": ("marginal counts", (5, 2)), "pattern counts": ("pattern counts", (-3, 7)),
           "unique marginal counts (negatives)": ("unique counts\n(negatives)", (-4, -17)),
           "unique-source patterns (lineage)": ("unique-source\npatterns (lineage)", (6, -12))}
    for ch, row in g.iterrows():
        free = ch in ("coordinate presence", "pattern presence", "marginal counts")
        d.scatter(row.aggregate_bits, row.oracle_robust_risk, s=30, color=C["blue"] if free else C["grey"],
                  marker="o" if free else "s", zorder=3)
        t, off = lab[ch]
        d.annotate(t, (row.aggregate_bits, row.oracle_robust_risk), xytext=off, textcoords="offset points",
                   fontsize=6.5, ha="right" if off[0] < 0 else "left")
    d.set_xlabel("bits per episode in the aggregate"); d.set_ylabel("minimax risk, $D=2$")
    d.set_title("(c) channels (oracle, held-out law)", loc="left"); d.grid(alpha=0.25, lw=0.5)
    d.set_xlim(0, 17); d.set_ylim(0, 0.23)
    hh, ll = a.get_legend_handles_labels()
    fig.legend(hh, ll, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1), fontsize=6.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_wholereport")


def figS_channels():
    g = pd.read_csv("results/editorial/fig1_channel_gaps.csv")
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    x = np.arange(len(g)); w = 0.26
    for i, (col, lab, c, h) in enumerate((("count", "firing counts, trained GBDT", C["orange"], ""),
                                           ("presence", "presence features, trained GBDT", C["blue"], "//"),
                                           ("negatives", "counts and negative reports, trained GBDT", C["green"], "..")) ):
        v = g[col].values
        ax.bar(x + (i - 1) * w, np.nan_to_num(v), w, color=c, hatch=h, edgecolor="white", lw=0.4, label=lab)
        for xi, vi in zip(x, v):
            if np.isnan(vi):
                ax.text(xi + (i - 1) * w, 0.004, "n/a", ha="center", fontsize=6, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(g.setting); ax.set_ylabel("Brier loss vs unique-count fuser")
    ax.set_ylim(0, 0.2); ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_channels")


def figS_sim_heatmaps():
    d = pd.read_csv("results/sim/sensitivity_cells.csv")
    rows = [("A_mean", "known", "positive reports $A$\nknown population"),
            ("F_mean", "known", "$A$ and negatives ($F$)\nknown population"),
            ("F_mean", "unknown", "$A$ and negatives ($F$)\nunknown population"),
            ("A+U_mean", "known", "$A$ and distinct-unit\ncount ($A{+}U$)")]
    kap = sorted(d.kappa.unique()); rhos = sorted(d.rho.unique()); qs = sorted(d.q.unique())
    fig, axs = plt.subplots(len(rows), len(kap), figsize=(6.4, 7.0), sharex=True, sharey=True)
    vmax = max(d[c].max() for c, _, _ in rows)
    for i, (col, pop, lab) in enumerate(rows):
        for j, k in enumerate(kap):
            z = d[(d.kappa == k) & (d["pop"] == pop) & (d.sil == 0)]
            M = np.array([[z[(z.rho == r) & (z.q == qq)][col].iloc[0] for qq in qs] for r in rhos])
            im = axs[i, j].imshow(M, cmap="cividis", vmin=0, vmax=vmax, origin="lower", aspect="auto")
            for a_ in range(len(rhos)):
                for b_ in range(len(qs)):
                    axs[i, j].text(b_, a_, f"{M[a_, b_] + 0.0:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=6,
                                   color="white" if M[a_, b_] < 0.55 * vmax else "black")
            axs[i, j].set_xticks(range(len(qs))); axs[i, j].set_xticklabels([f"{v:g}" for v in qs])
            axs[i, j].set_yticks(range(len(rhos))); axs[i, j].set_yticklabels([f"{v:g}" for v in rhos])
            if i == 0:
                axs[i, j].set_title(fr"$\kappa={k:g}$")
            if j == 0:
                axs[i, j].set_ylabel(lab + "\n" + r"affected fraction $\rho$", fontsize=7)
            if i == len(rows) - 1:
                axs[i, j].set_xlabel(r"negative-report loss $q$")
    fig.tight_layout(h_pad=1.6)
    cb = fig.colorbar(im, ax=axs, shrink=0.5, pad=0.02); cb.set_label("worst-case Brier risk of the channel minus that of $U$")
    save(fig, "figS_sim")


def figS_sim_silencing():
    d = pd.read_csv("results/sim/sensitivity_cells.csv")
    rows = [("F_mean", "known", "$A$ and negatives ($F$)\nknown population"), ("F_mean", "unknown", "$A$ and negatives ($F$)\nunknown population")]
    kap = sorted(d.kappa.unique()); rhos = sorted(d.rho.unique()); qs = sorted(d.q.unique())
    z0 = d[d.sil > 0]; vmin, vmax = min(z0.F_mean.min(), 0), max(z0.F_mean.max(), 0.01)
    lim = max(abs(vmin), abs(vmax))
    fig, axs = plt.subplots(2, len(kap), figsize=(6.4, 3.7), sharex=True, sharey=True)
    for i, (col, pop, lab) in enumerate(rows):
        for j, k in enumerate(kap):
            z = d[(d.kappa == k) & (d["pop"] == pop) & (d.sil > 0)]
            M = np.array([[z[(z.rho == r) & (z.q == qq)][col].iloc[0] for qq in qs] for r in rhos])
            im = axs[i, j].imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
            for a_ in range(len(rhos)):
                for b_ in range(len(qs)):
                    axs[i, j].text(b_, a_, f"{M[a_, b_] + 0.0:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=6,
                                   color="white" if abs(M[a_, b_]) > 0.6 * lim else "black")
            axs[i, j].set_xticks(range(len(qs))); axs[i, j].set_xticklabels([f"{v:g}" for v in qs])
            axs[i, j].set_yticks(range(len(rhos))); axs[i, j].set_yticklabels([f"{v:g}" for v in rhos])
            if i == 0:
                axs[i, j].set_title(fr"$\kappa={abs(k):g}$, silencing $0.5$")
            if j == 0:
                axs[i, j].set_ylabel(lab + "\n" + r"affected fraction $\rho$", fontsize=7)
            if i == 1:
                axs[i, j].set_xlabel(r"negative-report loss $q$")
    fig.tight_layout(h_pad=1.2)
    cb = fig.colorbar(im, ax=axs, shrink=0.7, pad=0.02); cb.set_label("worst-case Brier risk of $F$ minus that of $U$", fontsize=7)
    save(fig, "figS_sim_silencing")


def figS_redelivery_cap():
    r = pd.read_csv("results/redelivery_corrected/B/robust_risk.csv")
    groups = [("count rules", ["count_table", "count_gbdt", "clipped_count", "log_count"]),
              ("robust and reference rules", ["presence", "minimax", "weighted"])]
    names = dict(RULES)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.4), sharey=True, sharex=True)
    for j, (ds, name) in enumerate((("r10", "R10"), ("r6", "R6"))):
        z = r[r.dataset == ds].set_index("rule")
        for i, (gname, ks) in enumerate(groups):
            ax = axs[i, j]
            ends = []
            for k in ks:
                col, mk = RSTY[k]; ys = [z.loc[k, f"label_aware_D{d}"] for d in range(4)]
                ax.plot(range(4), ys, marker=mk, ms=4, color=col); ends.append([ys[-1], k])
            ends.sort()
            for a_ in range(1, len(ends)):  # keep end labels at least 0.007 apart
                ends[a_][0] = max(ends[a_][0], ends[a_ - 1][0] + 0.007)
            for yv, k in ends:
                ax.text(3.08, yv, names[k], fontsize=6.5, va="center", color=RSTY[k][0])
            ax.set_xlim(-0.2, 3.9); ax.set_xticks(range(4)); ax.grid(alpha=0.25, lw=0.5)
            ax.set_title(f"({'abcd'[2 * i + j]}) {name}, {gname}", loc="left")
            if i == 1:
                ax.set_xlabel("copy cap $D$ (rules fitted for $D=2$, not refitted)")
        axs[0, j].axvline(2, color=C["black"], lw=0.5, ls=":"); axs[1, j].axvline(2, color=C["black"], lw=0.5, ls=":")
    for i in (0, 1):
        axs[i, 0].set_ylabel("label-aware worst case")
    fig.tight_layout(h_pad=1.0)
    save(fig, "figS_redelivery_cap")


def figS_frontier():
    t = pd.read_csv("results/frontier/frontier_testbed.csv").groupby(["D", "eps"])[["ref_risk", "worst_risk"]].mean().reset_index()
    f = pd.read_csv("results/frontier/frontier_flight.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))

    def curve(ax, z, col, lab):
        z = z.sort_values("eps")
        ax.plot(z.ref_risk, z.worst_risk, color=col, lw=1.1, label=lab)
        ax.scatter(z.ref_risk.iloc[1:-1], z.worst_risk.iloc[1:-1], s=12, color=col, zorder=3)
        ax.scatter(z.ref_risk.iloc[[0]], z.worst_risk.iloc[[0]], s=30, marker="o", facecolor="white", edgecolor=col, zorder=4)
        ax.scatter(z.ref_risk.iloc[[-1]], z.worst_risk.iloc[[-1]], s=34, marker="*", color=col, zorder=4)
        for _, row in z.iterrows():
            if 0 < row.eps < 0.5:  # end points are marked by symbols; 0.5 and 1 nearly coincide
                ax.annotate(f"{row.eps:g}", (row.ref_risk, row.worst_risk), fontsize=6, xytext=(3, 1), textcoords="offset points", color=col)
        i = len(z) // 2
        ax.annotate("", xy=(z.ref_risk.iloc[i + 1], z.worst_risk.iloc[i + 1]), xytext=(z.ref_risk.iloc[i], z.worst_risk.iloc[i]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
    for (D, z), col in zip(t.groupby("D"), [C["blue"], C["orange"], C["green"]]):
        curve(axs[0], z, col, f"$D={D}$")
    for (sp, z), col in zip(f.groupby("split"), [C["blue"], C["orange"]]):
        z = z.assign(rw=z.ref_risk * z.n, ww=z.worst_risk * z.n).groupby("eps")[["rw", "ww", "n"]].sum()
        z = pd.DataFrame(dict(eps=z.index, ref_risk=z.rw / z.n, worst_risk=z.ww / z.n)).reset_index(drop=True)  # pooled items
        curve(axs[1], z, col,
              {"airline": "held-out airline", "week": "held-out date block"}[sp])
    for ax, title, xl in ((axs[0], "(a) testbed, mean over 108 folds", "held-out risk, no duplication"),
                          (axs[1], "(b) Flight, pooled held-out items", "held-out risk, natural copying")):
        ax.set_xlabel(xl); ax.set_ylabel("held-out worst-case risk"); ax.set_title(title, loc="left"); ax.grid(alpha=0.25, lw=0.5)
        h, l = ax.get_legend_handles_labels()
        h += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k"), plt.Line2D([], [], marker="*", ls="", color="k")]
        l += [r"$\varepsilon=0$ (trained rule)", r"$\varepsilon=1$ ($0.5$ nearly coincides)"]
        ax.legend(h, l, frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, "figS_frontier")


FLIGHT_RULES = [("brier_majority", r"hard majority vote $\mathbf{1}\{A>N\}$", "B"), ("brier_coverage", "coverage only ($A+N$)", "B"),
                ("brier_presence", "presence $P$", "A"), ("brier_minimax", r"plug-in minimax, cap $\hat D$", "A"),
                ("brier_unique", "unique clusters $U$", "C"), ("brier_count", "count $A$", "A"),
                ("brier_unique_neg", "unique clusters with negatives", "D"), ("brier_neg_only", "negatives only $N$", "B"),
                ("brier_count_neg", "count with negatives", "B"), ("brier_frac", "firing fraction $A/(A+N)$", "B")]
FCLS = {"A": ("positive reports only", C["blue"], ""), "B": ("positive and negative reports", C["orange"], "//"),
        "C": ("lineage proxy (clusters)", C["green"], ".."), "D": ("lineage proxy and negatives", C["purple"], "xx")}


def figS_flight():
    d = pd.read_csv("results/flight/audit_R2/flight_gold_exclusion_results.csv")
    d = d[d["mode"] == "A"].set_index("split")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, (sp, title) in zip(axs, (("week", "(a) held-out date block"), ("airline", "(b) held-out airline"))):
        y = np.arange(len(FLIGHT_RULES))[::-1]
        for yi, (k, _, g) in zip(y, FLIGHT_RULES):
            ax.barh(yi, d.loc[sp, k], color=FCLS[g][1], hatch=FCLS[g][2], edgecolor="white", lw=0.4)
        ax.set_yticks(y); ax.set_yticklabels([l for _, l, _ in FLIGHT_RULES]); ax.set_xlabel("Brier score"); ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.25, lw=0.5)
    fig.legend([Patch(facecolor=v[1], hatch=v[2], edgecolor="white") for v in FCLS.values()], [v[0] for v in FCLS.values()],
               frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.06), fontsize=6.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "figS_flight")
    # by held-out group
    keys = [("presence", "presence", "A"), ("count", "count", "A"), ("unique", "unique clusters", "C"),
            ("count_neg", "count with negatives", "B"), ("frac", "firing fraction", "B")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[4, 3]))
    for ax, (sp, title, lab) in zip(axs, (("week", "(a) by held-out date block", "date block"), ("airline", "(b) by held-out airline", "airline"))):
        g = json.loads(d.loc[sp, "groups"]); names = list(g); x = np.arange(len(names)); w = 0.16
        for i, (k, l, c) in enumerate(keys):
            ax.bar(x + (i - 2) * w, [g[n][k] for n in names], w, color=FCLS[c][1], hatch=FCLS[c][2] if k != "presence" else "",
                   alpha=0.45 if k == "presence" else 1, edgecolor="white", lw=0.4, label=l)
        shown = [str(int(n) + 1) if sp == "week" else n for n in names]  # date blocks numbered from 1, as in the tables
        ax.set_xticks(x); ax.set_xticklabels([f"{t}\n($n={g[n]['n']}$)" for t, n in zip(shown, names)]); ax.set_xlabel(lab)
        ax.set_title(title, loc="left"); ax.grid(axis="y", alpha=0.25, lw=0.5)
    axs[0].set_ylabel("Brier score")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=6.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "figS_flight_groups")


def figS_stability():
    full = pd.read_csv("results/finite_cap/saturation_stability_full.csv")
    boot = pd.read_csv("results/finite_cap/saturation_stability_boot.csv")
    lobo = pd.read_csv("results/finite_cap/saturation_stability_lobo.csv")
    full["key"] = full.dataset + " " + full.task.str.replace("_", " "); boot["key"] = boot.dataset + " " + boot.task.str.replace("_", " ")
    lobo["key"] = lobo.dataset + " " + lobo.task.str.replace("_", " ")
    keys = list(full.key)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, (col, title, xl) in zip(axs, (("D_sat", r"(a) exact cap $D_{\mathrm{sat}}$", r"$D_{\mathrm{sat}}$"),
                                          ("hdelta_4", r"(b) bound $h\delta_4$", r"$h\delta_D$ at $D=4$"),
                                          ("D_eps0.005", r"(c) tolerance cap, $\varepsilon=0.005$", r"$D_\varepsilon$"))):
        for yi, k in zip(y, keys):
            b = boot[boot.key == k][col].values; l = lobo[lobo.key == k][col].values
            rng = np.random.default_rng(yi)
            ax.scatter(b, yi + rng.uniform(-0.18, 0.18, len(b)), s=5, color=C["sky"], alpha=0.5, lw=0)
            ax.scatter(l, np.full(len(l), yi - 0.3), s=9, marker="|", color=C["orange"])
            ax.scatter(full[full.key == k][col], [yi], s=26, marker="D", color=C["black"], zorder=3)
        ax.set_title(title, loc="left"); ax.set_xlabel(xl); ax.grid(axis="x", alpha=0.25, lw=0.5)
    axs[0].set_yticks(y); axs[0].set_yticklabels(keys, fontsize=6.5)
    h = [plt.Line2D([], [], marker="D", ls="", color="k"), plt.Line2D([], [], marker="o", ls="", color=C["sky"]),
         plt.Line2D([], [], marker="|", ls="", color=C["orange"])]
    fig.legend(h, ["all blocks", "block bootstrap", "leave one block out"], frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.05))
    fig.tight_layout(w_pad=0.8)
    save(fig, "figS_stability")


def figS_compute():
    b = pd.read_csv("results/whole_report/out/benchmarks.csv")
    cold = pd.concat([pd.read_csv(x) for x in sorted(glob.glob("results/whole_report/out/comp_cold_*.csv"))])
    am = pd.concat([pd.read_csv(x) for x in sorted(glob.glob("results/whole_report/out/comp_amortised_*.csv"))])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    a = axs[0]
    for (K, M), z in cold.groupby(["K", "M"]):
        a.scatter(z.exact_s, z.clarabel_s, s=10, label=f"$K={K}$, $M={M}$", alpha=0.7)
    lim = [min(cold.exact_s.min(), cold.clarabel_s.min()) * 0.8, max(cold.exact_s.max(), cold.clarabel_s.max()) * 1.2]
    a.plot(lim, lim, color="k", lw=0.7); a.set_xscale("log"); a.set_yscale("log")
    from matplotlib.ticker import NullFormatter
    a.xaxis.set_minor_formatter(NullFormatter()); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("exact solver, s"); a.set_ylabel("generic solver (CLARABEL), s"); a.legend(frameon=False, fontsize=6.3)
    a.set_title("(a) single solves", loc="left")
    c = axs[1]
    diffs = pd.concat([cold.abs_diff, (b.exact_value - b.clarabel_value).abs()])
    c.hist(np.log10(diffs.clip(lower=1e-16)), bins=20, color=C["blue"], edgecolor="white", lw=0.4)
    c.set_xlabel(r"$\log_{10}|$exact $-$ generic$|$"); c.set_ylabel("solves"); c.set_title("(b) agreement of values", loc="left")
    d = axs[2]
    x = np.arange(len(am)); w = 0.38
    d.bar(x - w / 2, am.exact_total_s + am.build_once_s, w, color=C["blue"], label="exact (incl. graph build)")
    d.bar(x + w / 2, am.clarabel_total_s, w, color=C["orange"], hatch="//", edgecolor="white", lw=0.4, label="generic solver")
    d.set_xticks(x); d.set_xticklabels([f"$K={k}$, $M={m}$\n{n} laws" for k, m, n in zip(am.K, am.M, am.laws)], fontsize=6.5)
    d.set_ylabel("total time for all caps, s"); d.legend(frameon=False, fontsize=6.3, loc="upper left"); d.set_title(r"(c) $D_{\mathrm{sat}}$ search", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "figS_compute")


if __name__ == "__main__":
    fig_saturation(); fig_gap_bound(); fig_copycap(); fig_redelivery(); fig_wholereport()
    figS_channels(); figS_sim_heatmaps(); figS_sim_silencing(); figS_redelivery_cap(); figS_frontier(); figS_flight(); figS_stability(); figS_compute()
