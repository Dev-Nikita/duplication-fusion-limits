"""Label-blind (state-aware) whole-report copying: exact saturation at the pattern-presence level.

Mechanism class: Q(a | n) with support in R_D(n) (whole-report copying with cap D), common to both classes.
Claim (Proposition LB). Write P(n) = coordinate presence of n (which report types fire) and, in each cell c of P with both classes present,
w_c(n) = mu_1^c(n) - mu_0^c(n), mu_y^c = law of the state n given (Y=y, H=c). Then
    R*(C_A, label-blind, D) = R_B(P)
iff in every such cell the positive and negative parts of w_c can be coupled on pairs (n, m) with
R_D(n) and R_D(m) intersecting (the bounded-compatibility relation of Theorem 3), i.e. iff the bipartite
max-flow from w_c^+ to w_c^- over that relation carries the whole positive mass (Gale/Hall condition).

Checks:
  random : random rational laws, K in {2,3}; the exact max-flow criterion against
           (i) LP feasibility of a common kernel with sum_n w(n) Q(a|n) = 0 for all a (HiGHS) and
           (ii) the label-blind minimax value (convex programme, CLARABEL) against R_B(P);
           also checks that label-blind saturation implies label-aware saturation (exact, Theorem 3 core).
  campaign <design.json> <out.csv> : caps for the K=2 campaign laws (training pool and every test run).
"""
import sys, os, random, csv, json
from fractions import Fraction as F
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "whole_report_eval"))
import exact_core as X  # noqa: E402


def coord_support(n, P):
    return tuple(int(any(c and v[k] for c, v in zip(n, P))) for k in range(len(P[0])))


def cells(law):
    """cells of coordinate presence P(n): the coarsest information every observation A = sum t_v v reveals."""
    out = {}
    K = 2 if len(next(iter(law))[1]) == 3 else 3
    P = X.patterns(K)
    for (y, n), w in law.items():
        if w > 0:
            c = out.setdefault(coord_support(n, P), {})
            p = c.setdefault(n, [F(0), F(0)]); p[y] += F(w)
    return out


def bayes_P(law):
    r = F(0)
    for c in cells(law).values():
        p0 = sum(v[0] for v in c.values()); p1 = sum(v[1] for v in c.values())
        if p0 and p1:
            r += p0 * p1 / (p0 + p1)
    return r


def signed(cell):
    p0 = sum(v[0] for v in cell.values()); p1 = sum(v[1] for v in cell.values())
    if p0 == 0 or p1 == 0:
        return None
    return {n: v[1] / p1 - v[0] / p0 for n, v in cell.items() if v[1] / p1 != v[0] / p0}


def maxflow_ok(w, D, P, rc, value=False):
    """exact Edmonds-Karp: source->n (w+), n->m (inf) if R_D(n), R_D(m) meet, m->sink (w-)."""
    pos = [n for n, v in w.items() if v > 0]; neg = [n for n, v in w.items() if v < 0]
    R = lambda n: rc.setdefault((n, D), X.reach(n, D, P))
    adj = {i: [j for j, m in enumerate(neg) if R(pos[i]) & R(m)] for i in range(len(pos))}
    cap_s = [w[n] for n in pos]; cap_t = [-w[m] for m in neg]
    flow = {}  # (i,j) -> flow
    fs = [F(0)] * len(pos); ft = [F(0)] * len(neg)
    total = F(0)
    while True:
        # BFS in the residual graph: nodes ('s'), ('p',i), ('q',j), ('t')
        prev = {('s',): None}; dq = deque([('s',)]); found = None
        while dq and found is None:
            u = dq.popleft()
            if u == ('s',):
                nxt = [('p', i) for i in range(len(pos)) if cap_s[i] - fs[i] > 0]
            elif u[0] == 'p':
                i = u[1]; nxt = [('q', j) for j in adj[i]]
                if fs[i] > 0:
                    nxt.append(('s',))
            else:
                j = u[1]; nxt = [('p', i) for i in range(len(pos)) if flow.get((i, j), 0) > 0]
                if cap_t[j] - ft[j] > 0:
                    nxt.append(('t',))
            for v in nxt:
                if v not in prev:
                    prev[v] = u
                    if v == ('t',):
                        found = v; break
                    dq.append(v)
        if found is None:
            break
        path = []; v = found
        while prev[v] is not None:
            path.append((prev[v], v)); v = prev[v]
        def res(a, b):
            if a == ('s',) and b[0] == 'p':
                return cap_s[b[1]] - fs[b[1]]
            if a[0] == 'p' and b == ('s',):
                return fs[a[1]]
            if a[0] == 'p' and b[0] == 'q':
                return None  # infinite
            if a[0] == 'q' and b[0] == 'p':
                return flow.get((b[1], a[1]), F(0))
            if a[0] == 'q' and b == ('t',):
                return cap_t[a[1]] - ft[a[1]]
        bott = min(r for r in (res(a, b) for a, b in path) if r is not None)
        for a, b in path:
            if a == ('s',):
                fs[b[1]] += bott
            elif b == ('s',):
                fs[a[1]] -= bott
            elif a[0] == 'p' and b[0] == 'q':
                flow[(a[1], b[1])] = flow.get((a[1], b[1]), F(0)) + bott
            elif a[0] == 'q' and b[0] == 'p':
                flow[(b[1], a[1])] -= bott
            elif b == ('t',):
                ft[a[1]] += bott
        total += bott
    return (total, sum(cap_s)) if value else total == sum(cap_s)


def blind_saturated(law, D, P, rc):
    for c in cells(law).values():
        w = signed(c)
        if w and not maxflow_ok(w, D, P, rc):
            return False
    return True


def lp_ok(law, D, P, rc):
    from scipy.optimize import linprog
    for c in cells(law).values():
        w = signed(c)
        if not w:
            continue
        ns = list(w); var = [(n, a) for n in ns for a in rc.setdefault((n, D), X.reach(n, D, P))]
        idx = {v: i for i, v in enumerate(var)}; obs = sorted({a for _, a in var})
        A = np.zeros((len(ns) + len(obs), len(var))); b = np.zeros(len(ns) + len(obs))
        for k, n in enumerate(ns):
            for a in rc[(n, D)]:
                A[k, idx[(n, a)]] = 1
            b[k] = 1
        for k, a in enumerate(obs):
            for n in ns:
                if (n, a) in idx:
                    A[len(ns) + k, idx[(n, a)]] = float(w[n])
        r = linprog(np.zeros(len(var)), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        if r.status != 0:
            return False
    return True


def blind_value(law, D, P, rc):
    """label-blind minimax Brier value = max over common kernels of the Bayes risk (minimax theorem)."""
    import cvxpy as cp
    by_n = {}
    for (y, n), w in law.items():
        if w > 0:
            by_n.setdefault(n, [0.0, 0.0])[y] += float(w)
    ns = list(by_n); var = [(n, a) for n in ns for a in rc.setdefault((n, D), X.reach(n, D, P))]
    idx = {v: i for i, v in enumerate(var)}; q = cp.Variable(len(var), nonneg=True)
    cons = [cp.sum(cp.hstack([q[idx[(n, a)]] for a in rc[(n, D)]])) == 1 for n in ns]
    obs = {}
    for (n, a), i in idx.items():
        obs.setdefault(a, []).append((n, i))
    terms = []
    for a, lst in obs.items():
        p0 = sum(by_n[n][0] * q[i] for n, i in lst); p1 = sum(by_n[n][1] * q[i] for n, i in lst)
        if all(by_n[n][0] == 0 for n, _ in lst) or all(by_n[n][1] == 0 for n, _ in lst):
            continue
        terms.append(p0 - cp.quad_over_lin(p0, p0 + p1))
    if not terms:
        return 0.0
    pr = cp.Problem(cp.Maximize(cp.sum(cp.hstack(terms))), cons)
    try:
        pr.solve(solver="CLARABEL")
    except Exception:
        pass
    if q.value is None:
        pr.solve(solver="SCS", eps=1e-9, max_iters=200000)  # fallback when the interior-point solve fails
    qv = np.clip(q.value, 0, None); v = 0.0  # evaluate the objective with 0/0 := 0 (cvxpy reports nan there)
    for a, lst in obs.items():
        p0 = sum(by_n[n][0] * qv[i] for n, i in lst); p1 = sum(by_n[n][1] * qv[i] for n, i in lst)
        v += p0 * p1 / (p0 + p1) if p0 + p1 > 0 else 0.0
    return v


def aware_saturated(law, D, P, rc):
    edge = lambda n, m: bool(rc.setdefault((n, D), X.reach(n, D, P)) & rc.setdefault((m, D), X.reach(m, D, P)))
    return X.solve_law(law, edge)[0] == bayes_P(law)


def min_tv_lp(w, D, P, rc):
    """min over kernels on R_D of (1/2) sum_a |sum_n w(n) Q(a|n)| (HiGHS LP)."""
    from scipy.optimize import linprog
    ns = list(w); var = [(n, a) for n in ns for a in rc.setdefault((n, D), X.reach(n, D, P))]
    obs = sorted({a for _, a in var}); nq, ns_ = len(var), len(obs)
    idx = {v: i for i, v in enumerate(var)}; oi = {a: k for k, a in enumerate(obs)}
    c = np.r_[np.zeros(nq), 0.5 * np.ones(ns_)]
    Aeq = np.zeros((len(ns), nq + ns_))
    for k, n in enumerate(ns):
        for a in rc[(n, D)]:
            Aeq[k, idx[(n, a)]] = 1
    Aub = np.zeros((2 * ns_, nq + ns_))
    for (n, a), i in idx.items():
        Aub[oi[a], i] = float(w[n]); Aub[ns_ + oi[a], i] = -float(w[n])
    for k in range(ns_):
        Aub[k, nq + k] = -1; Aub[ns_ + k, nq + k] = -1
    r = linprog(c, A_ub=Aub, b_ub=np.zeros(2 * ns_), A_eq=Aeq, b_eq=np.ones(len(ns)), bounds=(0, None), method="highs")
    return r.fun


def quant(law, D, P, rc):
    """Proposition LB-Q: delta_c = t_c - F_c (exact); bounds sum h k delta^2 <= V_LB <= sum h delta."""
    lo = hi = F(0); tv_gap = 0.0; tot = sum(law.values())
    for c in cells(law).values():
        w = signed(c)
        if not w:
            continue
        Fl, t = maxflow_ok(w, D, P, rc, value=True); d = t - Fl
        p0 = sum(v[0] for v in c.values()); p1 = sum(v[1] for v in c.values())
        pc = (p0 + p1) / tot; pi = p1 / (p0 + p1); h = pc * pi * (1 - pi); k = 4 * pi * (1 - pi)
        lo += h * k * d * d; hi += h * d
        tv_gap = max(tv_gap, abs(min_tv_lp(w, D, P, rc) - float(d)))
    V = float(bayes_P(law)) - blind_value(law, D, P, rc)
    return float(lo), V, float(hi), tv_gap


def mode_quant(N, seed):
    rnd = random.Random(seed); st = dict(cases=0, tv_mismatch=0, lower_viol=0, upper_viol=0, lower_tight=0, upper_tight=0)
    rows = []
    for t in range(N):
        K = rnd.choice((2, 2, 3)); M = rnd.randint(2, 4 if K == 2 else 3); law = rand_law(K, M, rnd)
        if not law:
            continue
        P = X.patterns(K); rc = {}
        for D in range(0, 4):
            lo, V, hi, tg = quant(law, D, P, rc)
            st["cases"] += 1; st["tv_mismatch"] += tg > 1e-7
            st["lower_viol"] += V < lo - 1e-7; st["upper_viol"] += V > hi + 1e-7
            st["lower_tight"] += (hi > 1e-9 and abs(V - lo) < 1e-7); st["upper_tight"] += (hi > 1e-9 and abs(V - hi) < 1e-7)
            rows.append(dict(t=t, K=K, M=M, D=D, lower=lo, V_LB=V, upper=hi, tv_dev=tg))
    return st, rows


def rand_law(K, M, rnd):
    st = [s for s in X.states(K, M) if any(s)]
    k = rnd.randint(2, min(7, len(st)))
    pick = rnd.sample(st, k)
    # force a shared support for some atoms so that cells are mixed
    law = {}
    for n in pick:
        for y in (0, 1):
            if rnd.random() < 0.7:
                law[(y, n)] = law.get((y, n), 0) + rnd.randint(1, 9)
    tot = sum(law.values())
    return {k: F(v, tot) for k, v in law.items()} if tot else None


def mode_random(N=400, seed=7):
    rnd = random.Random(seed); stats = dict(cases=0, sat=0, lp_disagree=0, cvx_disagree=0, blind_not_aware=0,
                                             strictly_between=0)
    rows = []
    for t in range(N):
        K = rnd.choice((2, 2, 3)); M = rnd.randint(2, 4 if K == 2 else 3); law = rand_law(K, M, rnd)
        if not law:
            continue
        P = X.patterns(K); rc = {}
        for D in range(0, 4):
            sb = blind_saturated(law, D, P, rc); sl = lp_ok(law, D, P, rc)
            RB = bayes_P(law); vb = blind_value(law, D, P, rc); sc = abs(float(RB) - vb) < 1e-6
            sa = aware_saturated(law, D, P, rc)
            stats["cases"] += 1; stats["sat"] += sb
            stats["lp_disagree"] += sb != sl; stats["cvx_disagree"] += sb != sc
            stats["blind_not_aware"] += sb and not sa; stats["strictly_between"] += sa and not sb
            rows.append(dict(t=t, K=K, M=M, D=D, blind_flow=sb, blind_lp=sl, blind_cvx=sc, aware=sa,
                             RB_P=float(RB), V_blind=vb))
    return stats, rows


def mode_campaign(design_path, out):
    import phasec as PC
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    design = json.load(open(design_path)); P = X.patterns(2); rows = []
    import pandas as pd
    sets = [("train_pool", [os.path.join(root, r) for r in design["train"]])] + \
           [(os.path.basename(r), [os.path.join(root, r)]) for r in design["test"]]
    for name, runs in sets:
        law = PC.law_of(pd.concat([PC.load_run(r)[0] for r in runs]))
        law = {k: F(v) for k, v in law.items()}
        rc = {}; RB = bayes_P(law)
        for D in (0, 1, 2, 4):
            vb = blind_value(law, D, P, rc)
            rows.append(dict(law=name, D=D, RB_P=float(RB), V_blind=vb, blind_gap=float(RB) - vb,
                             blind_saturated=blind_saturated(law, D, P, rc),
                             aware_saturated=aware_saturated(law, D, P, rc)))
            print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "quant":
        st, rows = mode_quant(int(sys.argv[2]), int(sys.argv[3]))
        print(st)
        with open(sys.argv[4], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    elif sys.argv[1] == "random":
        st, rows = mode_random(int(sys.argv[2]) if len(sys.argv) > 2 else 400)
        print(st)
        if len(sys.argv) > 3:
            with open(sys.argv[3], "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    else:
        mode_campaign(sys.argv[2], sys.argv[3])
