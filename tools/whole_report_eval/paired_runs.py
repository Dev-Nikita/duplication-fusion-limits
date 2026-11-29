"""Paired run-level summary of the two-type experiment (post hoc, descriptive): per test run, mean, sd, range and a
t-interval that assumes independent runs. Usage: python3 paired_runs.py <results/multitype/main> <out.csv>"""
import sys, os
import numpy as np, pandas as pd
from scipy import stats


def main(d, out):
    h = pd.read_csv(os.path.join(d, "hypotheses.csv")); m = pd.read_csv(os.path.join(d, "model_worst_case.csv"))
    z = {k: m[m.D == 2].pivot(index="run", columns="rule", values=k).loc[h.run] for k in ("wc_label", "wc_state")}
    rows = []

    def add(name, v, kind):
        v = np.asarray(v, float); mu, sd = v.mean(), v.std(ddof=1); hw = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
        rows.append(dict(contrast=name, kind=kind, **dict(zip(h.run, v)), mean=mu, sd=sd, min=v.min(), max=v.max(),
                         t95_lo=mu - hw, t95_hi=mu + hw, positive_runs=int((v > 0).sum())))
    for r in ("count_table", "logistic_log", "logistic_clip"):
        add(f"label-aware worst case, {r} minus whole-report minimax", z["wc_label"][r] - z["wc_label"]["minimax_whole_D"], "H2 contrast")
    for r in ("count_table", "logistic_log", "logistic_clip"):
        add(f"label-blind worst case, {r} minus whole-report minimax", z["wc_state"][r] - z["wc_state"]["minimax_whole_D"], "descriptive")
    add("H2 margin (minimum over the count rules)", h.H2_min_margin, "H2")
    add("H1 statistic (oracle)", h.H1_stat, "H1"); add("J2 (oracle)", h.J_oracle, "H3a")
    add("J2 deploy (fitted)", h.J_deploy, "descriptive"); add("H4 margin", h.H4_margin, "H4")
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
