"""External multi-sensor structure analysis (protocol: experiments/ext/multisensor_structure_protocol.md).

Usage (from the repository root):
  python3 experiments/ext/multisensor_structure.py features            -> data_external/*/features.npz
  python3 experiments/ext/multisensor_structure.py analyse <hydraulic|gas> [task ...] -> results/multisensor/
"""
import sys, os, json, csv, time
from fractions import Fraction as F
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "whole_report_eval"))
import wr_k2 as W  # noqa: E402

HYD = os.path.join(ROOT, "data_external", "uci_hydraulic")
GAS = os.path.join(ROOT, "data_external", "uci_gas_drift", "Dataset")
OUT = os.path.join(ROOT, "results", "multisensor")
HYD_CH = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]
D = 2; EPS = 0.005; MIN_CLASS = 30


# ------------------------------------------------------------------ features
def features():
    mean, std = [], []
    for ch in HYD_CH:
        x = pd.read_csv(os.path.join(HYD, ch + ".txt"), sep="\t", header=None).values
        mean.append(x.mean(1)); std.append(x.std(1)); print(ch, x.shape, flush=True)
    prof = pd.read_csv(os.path.join(HYD, "profile.txt"), sep="\t", header=None).values
    np.savez(os.path.join(HYD, "features.npz"), mean=np.array(mean).T, std=np.array(std).T, profile=prof)
    rows = []
    for b in range(1, 11):
        for line in open(os.path.join(GAS, f"batch{b}.dat")):
            parts = line.split(); lab = parts[0].split(";")
            v = np.zeros(128)
            for kv in parts[1:]:
                k, val = kv.split(":"); v[int(k) - 1] = float(val)
            rows.append((b, int(lab[0]), float(lab[1]) if len(lab) > 1 else np.nan, v))
    np.savez(os.path.join(GAS, "features.npz"), batch=np.array([r[0] for r in rows]), gas=np.array([r[1] for r in rows]),
             conc=np.array([r[2] for r in rows]), X=np.array([r[3] for r in rows]))
    print("gas", len(rows))


# ------------------------------------------------------------------ reports (thresholds from the training partition only)
def states_from_types(t1, t2):
    """t1, t2: episodes x sources booleans (type order as in the protocol). Returns n = (n01, n10, n11) per episode."""
    n01 = (~t1 & t2).sum(1); n10 = (t1 & ~t2).sum(1); n11 = (t1 & t2).sum(1)
    return np.column_stack([n01, n10, n11]).astype(int)


def hydraulic():
    z = np.load(os.path.join(HYD, "features.npz")); mean, std, prof = z["mean"], z["std"], z["profile"]
    N = len(mean); blocks = np.array_split(np.arange(N), 10); unit = np.zeros(N, int)
    for i, b in enumerate(blocks):
        unit[b] = i + 1
    train = unit % 2 == 1
    lo, hi = np.percentile(mean[train], 10, axis=0), np.percentile(mean[train], 90, axis=0)
    vhi = np.percentile(std[train], 90, axis=0)
    L = (mean < lo) | (mean > hi); V = std > vhi
    n = states_from_types(L, V)
    tasks = {"cooler": (prof[:, 0] < 100).astype(int), "valve": (prof[:, 1] < 100).astype(int),
             "pump": (prof[:, 2] > 0).astype(int), "accumulator": (prof[:, 3] < 130).astype(int)}
    return n, unit, train, {k: (np.ones(N, bool), y) for k, y in tasks.items()}, len(HYD_CH)


def gas():
    z = np.load(os.path.join(GAS, "features.npz")); X, g, unit = z["X"], z["gas"], z["batch"]
    train = unit <= 5
    S = np.abs(X[:, 0::8]); T = np.abs(X[:, 4::8])  # dR and EMAi(0.1) of each of the 16 sensors
    s_thr = np.percentile(S[train], 80, axis=0); t_thr = np.percentile(T[train], 80, axis=0)
    n = states_from_types(S > s_thr, T > t_thr)
    tasks = {f"gas{i}v{j}": ((g == i) | (g == j), (g == j).astype(int)) for i in range(1, 7) for j in range(i + 1, 7)}
    return n, unit, train, tasks, 16


# ------------------------------------------------------------------ rules
class OrderRule:
    """smoothed table on (sign(A0 - A1), coordinate presence), backing off to coordinate presence."""
    def __init__(self, obs, back):
        c = {}
        for y, a0, a1 in obs:
            k = (int(np.sign(a0 - a1)), a0 > 0, a1 > 0); n0, n1 = c.get(k, (0, 0)); c[k] = (n0 + (y == 0), n1 + (y == 1))
        self.c, self.back = c, back

    def __call__(self, a0, a1):
        b = self.back(a0, a1); out = b.copy()
        for i, (x, z) in enumerate(zip(a0, a1)):
            k = (int(np.sign(x - z)), x > 0, z > 0)
            if k in self.c:
                n0, n1 = self.c[k]; out[i] = (n1 + b[i]) / (n0 + n1 + 1)
        return out


def copied_obs(ns, ys, rng, draws=5):
    out = []
    for n, y in zip(ns, ys):
        for _ in range(draws):
            t = [int(rng.integers(1, D + 2, size=c).sum()) if c else 0 for c in n]  # each original 1..D+1 deliveries
            out.append((int(y), t[1] + t[2], t[0] + t[2]))
    return out


def law(ns, ys):
    cnt = {}
    for n, y in zip(ns, ys):
        k = (int(y), tuple(int(c) for c in n)); cnt[k] = cnt.get(k, 0) + 1
    return W.law_from_counts(cnt)


def pat_presence_rule(ns, ys):
    prior = float(np.mean(ys)); c = {}
    for n, y in zip(ns, ys):
        k = tuple(int(v > 0) for v in n); n0, n1 = c.get(k, (0, 0)); c[k] = (n0 + (y == 0), n1 + (y == 1))
    t = {k: (n1 + prior) / (n0 + n1 + 1) for k, (n0, n1) in c.items()}
    return lambda ns2: np.array([t.get(tuple(int(v > 0) for v in n), prior) for n in ns2])


def stats(lw, rules, M, ns, ys, pp):
    RBp = float(W.bayes(W.channel_law(lw, W.presence).values()))
    Vinf = float(W.minimax(lw, "whole", W.INF)[0]); VD = float(W.minimax(lw, "whole", D)[0])
    VcD = float(W.minimax(lw, "coord", D)[0])
    wc = {k: W.worst_case(f, lw, "whole", D, "label", M) for k, f in rules.items()}
    base = [k for k in wc if k not in ("minimax_whole_D", "coordinate_presence")]
    ppb = float(np.mean((pp(ns) - ys) ** 2))
    return dict(RB_presence=RBp, V_whole_inf=Vinf, V_whole_D2=VD, V_coord_D2=VcD, H1=RBp - Vinf, J2=VcD - VD,
                G2=Vinf - VD, E3_margin=min(wc[k] for k in base) - wc["minimax_whole_D"],
                E3_best_baseline=min(base, key=lambda k: wc[k]), E4_margin=wc["minimax_whole_D"] - ppb,
                pattern_presence_brier=ppb, **{f"WC_{k}": v for k, v in wc.items()})


def analyse(ds, only):
    os.makedirs(OUT, exist_ok=True)
    n, unit, train, tasks, M = hydraulic() if ds == "hydraulic" else gas()
    rows, urows = [], []
    for name, (mask, y) in tasks.items():
        if only and name not in only:
            continue
        tr, te = mask & train, mask & ~train
        c = [int(((y == k) & tr).sum()) for k in (0, 1)] + [int(((y == k) & te).sum()) for k in (0, 1)]
        row = dict(dataset=ds, task=name, train_y0=c[0], train_y1=c[1], test_y0=c[2], test_y1=c[3],
                   eligible=min(c) >= MIN_CLASS)
        if not row["eligible"]:
            rows.append(row); print(row, flush=True); continue
        t0 = time.time(); ntr, ytr = n[tr], y[tr]
        obs = [(int(yy), int(a[1] + a[2]), int(a[0] + a[2])) for a, yy in zip(ntr, ytr)]  # uncopied marginal counts
        pres = W.PresenceRule(obs)
        rules = {"coordinate_presence": pres, "count_table": W.CountTable(obs, pres),
                 "logistic_log": W.Logistic(obs, "log", M), "logistic_clip": W.Logistic(obs, "clip", M),
                 "order_rule": OrderRule(obs, pres),
                 "logistic_log_copyaug": W.Logistic(copied_obs(ntr, ytr, np.random.default_rng(20261130)), "log", M),
                 "minimax_whole_D": W.MinimaxRule(law(ntr, ytr), "whole", D, pres)}
        pp = pat_presence_rule(ntr, ytr)
        row.update(stats(law(n[te], y[te]), rules, M, n[te], y[te], pp)); row["seconds"] = round(time.time() - t0, 1)
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        for u in sorted(set(unit[te])):
            m = te & (unit == u)
            if len(set(y[m])) < 2:
                continue
            s = stats(law(n[m], y[m]), rules, M, n[m], y[m], pp)
            urows.append(dict(dataset=ds, task=name, unit=int(u), episodes=int(m.sum()),
                              **{k: s[k] for k in ("H1", "J2", "G2", "E3_margin", "E4_margin")}))
    tag = ds + ("_" + "_".join(only) if only else "")
    for fn, rr in ((f"{tag}_tasks.csv", rows), (f"{tag}_units.csv", urows)):
        if rr:
            keys = list(dict.fromkeys(k for r in rr for k in r))
            with open(os.path.join(OUT, fn), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rr)


if __name__ == "__main__":
    if sys.argv[1] == "features":
        features()
    else:
        analyse(sys.argv[2], sys.argv[3:])
