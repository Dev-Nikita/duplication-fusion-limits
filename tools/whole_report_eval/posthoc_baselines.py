"""Post hoc baselines on the recorded K=2 campaign (not part of the frozen analysis; added after the evaluation).

Order rule (smoothed table on sign(A0 - A1) and coordinate presence) and a logistic on log counts trained on
whole-report copies drawn from the cap-D class (each original delivered 1..D+1 times, five draws per training
episode). Both are trained on the same S1 training observations or training states as the frozen baselines and
evaluated by the same exact label-aware worst case (D = 2) on each test-run law.
Usage: python3 posthoc_baselines.py <design.json> <out.csv>"""
import sys, os, json, csv
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments", "ext"))
import phasec as PC, wr_k2 as W  # noqa: E402
from multisensor_structure import OrderRule, copied_obs  # noqa: E402

design = json.load(open(sys.argv[1])); D = design["D"]; root = os.path.abspath(os.path.join(os.path.dirname(sys.argv[1]), "..", "..", ".."))
R = lambda r: os.path.join(root, r)
M = int(PC.load_run(R(design["train"][0]))[0].M.iloc[0])
tro = pd.concat([PC.episode_obs(R(r), design["train_regime"], D, design["grace_s"]) for r in design["train"]]); tro = tro[tro.conforming]
obs = [(int(y), int(a), int(b)) for y, a, b in zip(tro.y, tro.A0, tro.A1)]
trn = pd.concat([PC.load_run(R(r))[0] for r in design["train"]]); trn = trn[trn.missing == 0]
ns = trn[["n01", "n10", "n11"]].values; ys = trn.y.values
pres = W.PresenceRule(obs)
rules = {"count_table": W.CountTable(obs, pres), "logistic_log": W.Logistic(obs, "log", M),
         "logistic_clip": W.Logistic(obs, "clip", M), "order_rule": OrderRule(obs, pres),
         "logistic_log_copyaug": W.Logistic(copied_obs(ns, ys, np.random.default_rng(20261130)), "log", M),
         "minimax_whole_D": W.MinimaxRule(PC.law_of(pd.concat([PC.load_run(R(r))[0] for r in design["train"]])), "whole", D, pres)}
rows = []
for r in design["test"]:
    law = PC.law_of(PC.load_run(R(r))[0])
    row = {"run": os.path.basename(r)}
    row.update({k: W.worst_case(f, law, "whole", D, "label", M) for k, f in rules.items()})
    row.update({"obs_" + k: W.observed_risk(f, law) for k, f in rules.items()})
    rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
