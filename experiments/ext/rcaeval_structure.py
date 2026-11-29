"""RCAEval whole-report structure analysis; implements experiments/ext/rcaeval_structure_protocol.md exactly.
Usage: python3 rcaeval_structure.py <RE2.zip> <out_dir>"""
import sys, os, io, zipfile, json, csv
from collections import Counter, defaultdict
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "whole_report_eval"))
import wr_k2 as W  # noqa: E402

WIN = {"H": (-600, -420), "N": (-360, -180), "F": (60, 240)}
SYSTEMS = ["RE2-OB", "RE2-TT"]


def service(col):
    return col.split("_", 1)[0]


def per_source(lat, err, t0, w):
    a, b = WIN[w]; m = (lat.time >= t0 + a) & (lat.time < t0 + b)
    out = {}
    for s in sorted({service(c) for c in lat.columns if c != "time"}):
        if s.startswith("traceservice"):
            continue
        cols = [c for c in lat.columns if c != "time" and service(c) == s]
        lv = lat.loc[m, cols].values.ravel(); lv = lv[lv > 0]
        ev = err.loc[m.values, [c for c in cols if c in err.columns]].values.ravel().astype(float)
        ev = ev[~np.isnan(ev)]  # amendment A1: missing error samples are ignored, not propagated
        out[s] = (float(lv.mean()) if len(lv) else None, float(ev.mean()) if len(ev) else 0.0)
    return out


def pattern(cur, hist, fl, ei):
    (lw, ew), (lh, eh) = cur, hist
    if lw is None or lh is None:
        return None  # missing
    return (int(lw >= fl * lh), int(ew >= eh + ei))


def load(zpath):
    z = zipfile.ZipFile(zpath); cases = defaultdict(dict)
    for n in z.namelist():
        p = n.split("/")
        if len(p) == 5 and p[1] in SYSTEMS and p[4] in ("tracets_lat.csv", "tracets_err.csv", "inject_time.txt"):
            cases[(p[1], p[2], p[3])][p[4]] = n
    out = []
    for (sysn, fault, rep), f in sorted(cases.items()):
        if len(f) < 3:
            continue
        t0 = int(z.read(f["inject_time.txt"]).decode().strip()[:10])
        lat = pd.read_csv(io.BytesIO(z.read(f["tracets_lat.csv"]))); err = pd.read_csv(io.BytesIO(z.read(f["tracets_err.csv"])))
        win = {w: per_source(lat, err, t0, w) for w in WIN}
        out.append(dict(system=sysn, fault=fault.rsplit("_", 1)[-1], case=fault, rep=rep, win=win))
    return out


def episodes(cases, task, fl, ei):
    eps = []
    for c in cases:
        sel = []
        if task == "T1":
            sel = [("N", 0), ("F", 1)]
        elif task == "T2" and c["fault"] in ("delay", "loss"):
            sel = [("F", 0 if c["fault"] == "delay" else 1)]
        for w, y in sel:
            cnt = Counter(); miss = 0
            for s, cur in c["win"][w].items():
                p = pattern(cur, c["win"]["H"].get(s, (None, 0.0)), fl, ei)
                if p is None:
                    miss += 1
                elif p != (0, 0):
                    cnt[p] += 1
            n = (cnt[(0, 1)], cnt[(1, 0)], cnt[(1, 1)])  # (n01, n10, n11)
            eps.append(dict(system=c["system"], rep=c["rep"], y=y, n=n, missing=miss))
    return eps


def stats(eps):
    law = W.law_from_counts(Counter((e["y"], e["n"]) for e in eps))
    rbp = W.bayes(W.channel_law(law, W.presence).values())
    vinf = W.minimax(law, "whole", W.INF)[0]
    r = dict(episodes=len(eps), share_y1=float(np.mean([e["y"] for e in eps])), H1=float(rbp - vinf),
             RB_coord_presence=float(rbp), R_whole_inf=float(vinf),
             RB_pattern_presence=float(W.bayes(W.channel_law(law, lambda n: tuple(int(c > 0) for c in n)).values())))
    for D in (1, 2, 4):
        r[f"J{D}"] = float(W.minimax(law, "coord", D)[0] - W.minimax(law, "whole", D)[0])
    G, B, _, V2 = W.gap_bound(law, 2); r.update(G2=float(G), B2=float(B), R_whole_2=float(V2))
    for y in (0, 1):
        ey = [e for e in eps if e["y"] == y]
        tot = sum(sum(e["n"]) for e in ey) or 1
        r[f"y{y}_share_10"] = sum(e["n"][1] for e in ey) / tot; r[f"y{y}_share_01"] = sum(e["n"][0] for e in ey) / tot
        r[f"y{y}_share_11"] = sum(e["n"][2] for e in ey) / tot
        r[f"y{y}_both_exclusive"] = float(np.mean([e["n"][0] > 0 and e["n"][1] > 0 for e in ey])) if ey else float("nan")
        r[f"y{y}_no_report"] = float(np.mean([sum(e["n"]) == 0 for e in ey])) if ey else float("nan")
        r[f"y{y}_missing_per_episode"] = float(np.mean([e["missing"] for e in ey])) if ey else float("nan")
    return r


def main(zpath, out):
    os.makedirs(out, exist_ok=True)
    cases = load(zpath)
    rows = []
    for fl, ei, kind in [(1.5, 0.05, "primary"), (1.25, 0.05, "secondary"), (2.0, 0.05, "secondary"),
                         (1.5, 0.02, "secondary"), (1.5, 0.10, "secondary")]:
        for task in ("T1", "T2"):
            eps = episodes(cases, task, fl, ei)
            for sysn in SYSTEMS:
                es = [e for e in eps if e["system"] == sysn]
                if not es:
                    continue
                M = max(len(c["win"]["N"]) for c in cases if c["system"] == sysn)
                rows.append(dict(kind=kind, L_factor=fl, E_increment=ei, task=task, system=sysn, M=M, leave_out="none", **stats(es)))
                if kind == "primary":
                    for rp in sorted({e["rep"] for e in es}):
                        rows.append(dict(kind="stability", L_factor=fl, E_increment=ei, task=task, system=sysn, M=M,
                                         leave_out=rp, **stats([e for e in es if e["rep"] != rp])))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "rcaeval_structure.csv"), index=False)
    print(df[df.kind == "primary"][["task", "system", "episodes", "H1", "J2", "G2", "B2", "RB_pattern_presence", "R_whole_2",
                                    "y0_both_exclusive", "y1_both_exclusive"]].round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
