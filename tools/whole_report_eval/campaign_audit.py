"""Independent audit of the recorded two-type campaign, from the raw files only (no Phase-C code is imported).

For every run it checks the archive checksum, rebuilds the whole reports from the raw probe records with a separate
implementation of the frozen thresholds and compares them with the recorded originals, checks the ground truth and the
split, and summarises the deliveries of every regime. It also gives the composition of the report patterns by class
and structural condition, and the realised copy distributions.

Usage: python3 campaign_audit.py <runs_dir> <design.json> <thresholds.json> <out_dir>
Writes run_audit.csv, regime_audit.csv, patterns_by_condition.csv, copy_distribution.csv, checks.txt."""
import sys, os, json, glob, hashlib, csv
from datetime import datetime
from collections import Counter, defaultdict

PATS = ((1, 0), (0, 1), (1, 1))


def ts(s):
    s = s.rstrip("Z"); base, _, frac = s.partition(".")
    return datetime.fromisoformat(base).timestamp() + (float("0." + frac) if frac else 0.0)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def rebuild(run, thr):
    """whole reports from the raw probe records (independent of make_reports.py)."""
    out = {}
    for p in glob.glob(os.path.join(run, "phaseA", "probe_*.jsonl")):
        for r in jl(p):
            if r["n_req"] < thr["min_requests"]:
                continue
            bad = r["n_5xx"] + r["n_reset"] + r["n_timeout"]
            pat = (int(r["p90_ms"] > thr["latency_p90_ms"]), int(bad >= thr["error_share"] * r["n_req"]))
            if pat != (0, 0):
                out[(r["episode"], r["source"])] = pat
    return out


def main(runs_dir, design_path, thr_path, out):
    os.makedirs(out, exist_ok=True)
    design = json.load(open(design_path)); thr = json.load(open(thr_path))
    names = [os.path.basename(r) for r in design["train"] + design["test"]]
    checks = []
    sums = dict(l.split()[::-1] for l in open(os.path.join(runs_dir, "SHA256SUMS.runs")) if l.strip())
    tr, te = set(os.path.basename(r) for r in design["train"]), set(os.path.basename(r) for r in design["test"])
    checks.append(f"split disjoint: {not (tr & te)}; train {sorted(tr)}; test {sorted(te)}")
    run_rows, reg_rows, pat_rows, copy_rows = [], [], [], []
    report_hashes = {}
    for name in names:
        run = os.path.join(runs_dir, name)
        tgz = os.path.join(runs_dir, name + ".tgz")
        ok_sum = os.path.exists(tgz) and sums.get(name + ".tgz") == sha(tgz)
        rec = jl(os.path.join(run, "reports.jsonl"))
        recorded = {(r["root_event_id"].rsplit("-", 2)[1], r["source_id"]): tuple(r["pattern"]) for r in rec}
        recorded = {(int(e), s): p for (e, s), p in recorded.items()}
        rebuilt = rebuild(run, thr)
        same_reports = recorded == rebuilt
        report_hashes[name] = hashlib.sha256(json.dumps(sorted(recorded.items())).encode()).hexdigest()
        truth = {t["episode"]: t for t in jl(os.path.join(run, "truth", "truth.jsonl"))}
        probe_eps = set()
        missing = 0
        for p in glob.glob(os.path.join(run, "phaseA", "probe_*.jsonl")):
            rs = jl(p); probe_eps |= {r["episode"] for r in rs}
            missing += sum(1 for r in rs if r["n_req"] < thr["min_requests"])
        n_src = len(glob.glob(os.path.join(run, "phaseA", "probe_*.jsonl")))
        missing += len(probe_eps) * n_src - sum(1 for p in glob.glob(os.path.join(run, "phaseA", "probe_*.jsonl")) for _ in open(p))
        exit_codes = [l.strip() for l in open(os.path.join(run, "exit_codes.txt")) if l.strip()]
        y = Counter(t["y"] for t in truth.values()); cond = Counter(t["condition"] for t in truth.values())
        meta = json.load(open(os.path.join(run, "phaseB", "run_meta.json")))
        payload_keys = set()
        for r in rec:
            payload_keys |= set(r)
        run_rows.append(dict(run=name, split="train" if name in tr else "test", archive_checksum_ok=ok_sum,
                             exit_codes_ok=(len(exit_codes) == 7 and set(exit_codes) == {"0"}), episodes=len(truth),
                             truth_matches_probes=set(truth) == probe_eps, y0=y[0], y1=y[1],
                             nested=cond["nested"], mixed=cond["mixed"], opposing=cond["opposing"],
                             originals=len(rec), reports_rebuilt_identical=same_reports, missing_probe_records=missing,
                             payload_fields_ok=payload_keys <= {"episode_id", "source_id", "root_event_id", "pattern"},
                             broker=meta.get("server"), seed=meta.get("seed")))
        # pattern composition by class and condition
        by_ep = defaultdict(Counter)
        for (e, s), p in recorded.items():
            by_ep[e][p] += 1
        grp = defaultdict(lambda: Counter())
        for e, t in truth.items():
            g = grp[(t["condition"], t["y"])]; c = by_ep.get(e, Counter())
            g["episodes"] += 1
            for p in PATS:
                g["".join(map(str, p))] += c[p]
            sup = {p for p in PATS if c[p]}
            g["empty"] += not sup
            g["both_exclusive"] += ((1, 0) in sup and (0, 1) in sup)
            g["order_L_gt_E"] += (c[(1, 0)] + c[(1, 1)] > c[(0, 1)] + c[(1, 1)])
            g["order_E_gt_L"] += (c[(0, 1)] + c[(1, 1)] > c[(1, 0)] + c[(1, 1)])
        for (cn, yy), g in sorted(grp.items()):
            nrep = g["10"] + g["01"] + g["11"]
            pat_rows.append(dict(run=name, condition=cn, y=yy, episodes=g["episodes"], reports=nrep,
                                 share_10=g["10"] / max(nrep, 1), share_01=g["01"] / max(nrep, 1), share_11=g["11"] / max(nrep, 1),
                                 episodes_no_report=g["empty"], episodes_both_exclusive=g["both_exclusive"],
                                 episodes_L_gt_E=g["order_L_gt_E"], episodes_E_gt_L=g["order_E_gt_L"]))
        # regimes
        roots = {r["root_event_id"]: r for r in rec}
        for p in sorted(glob.glob(os.path.join(run, "phaseB", "deliveries_*.jsonl"))):
            rg = p.rsplit("_", 1)[1][:-6]; D = 2
            dl = jl(p); pub = jl(os.path.join(run, "phaseB", f"published_{rg}.jsonl"))
            last = defaultdict(float)
            for q in pub:
                last[q["episode_id"]] = max(last[q["episode_id"]], ts(q["published_at"]))
            # an episode's window closes at the last publication of any episode up to it, plus the grace time
            order = sorted(truth); close, run_last = {}, float("-inf")
            for e in order:
                eid = f"{name}-{e}"
                if eid in last:
                    run_last = max(run_last, last[eid])
                close[eid] = run_last + design["grace_s"]
            mult = Counter(); late = 0; changed = 0
            for d in dl:
                mult[d["root_event_id"]] = max(mult[d["root_event_id"]], d["num_delivered"])
                late += ts(d["received_at"]) > close[d["episode_id"]]
                changed += tuple(d["pattern"]) != tuple(roots[d["root_event_id"]]["pattern"])
            hist = Counter(mult.get(r, 0) for r in roots)
            never = hist.get(0, 0); above = sum(v for k, v in hist.items() if k > D + 1)
            bad_eps = {roots[r]["episode_id"] for r in roots if mult.get(r, 0) == 0 or mult.get(r, 0) > D + 1}
            late_eps = {d["episode_id"] for d in dl if ts(d["received_at"]) > close[d["episode_id"]]}
            nonconf = bad_eps | late_eps
            nc_y = Counter(truth[int(e.rsplit("-", 1)[1])]["y"] for e in nonconf)
            reg_rows.append(dict(run=name, regime=rg, originals=len(roots), deliveries=len(dl),
                                 copies_per_original=(len(dl) - len(roots)) / len(roots), never_delivered=never,
                                 above_cap=above, late_deliveries=late, pattern_changed=changed,
                                 nonconforming_episodes=len(nonconf), nonconforming_y0=nc_y[0], nonconforming_y1=nc_y[1]))
            for k in sorted(hist):
                copy_rows.append(dict(run=name, regime=rg, deliveries=k, originals=hist[k]))
    checks.append(f"distinct originals in every run: {len(set(report_hashes.values())) == len(report_hashes)}")
    for fn, rows in (("run_audit.csv", run_rows), ("regime_audit.csv", reg_rows),
                     ("patterns_by_condition.csv", pat_rows), ("copy_distribution.csv", copy_rows)):
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    allok = all(r["archive_checksum_ok"] and r["exit_codes_ok"] and r["truth_matches_probes"] and r["reports_rebuilt_identical"]
                and r["payload_fields_ok"] and r["episodes"] == 400 for r in run_rows)
    prim = [r for r in reg_rows if r["regime"] != "S6"]
    allok &= all(r["never_delivered"] == 0 and r["above_cap"] == 0 and r["late_deliveries"] == 0 and r["pattern_changed"] == 0
                 for r in prim)
    checks.append(f"all run checks and S0-S5 delivery checks pass: {allok}")
    open(os.path.join(out, "checks.txt"), "w").write("\n".join(checks) + "\n")
    print("\n".join(checks))
    return allok


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:5]) else 1)
