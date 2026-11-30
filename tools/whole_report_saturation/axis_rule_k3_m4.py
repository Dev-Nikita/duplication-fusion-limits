"""K=3, M=4: separating-axis rule (9 plane normals) vs exact lattice enumeration, one cap D per call.
Extends the M <= 3 check of axis_rule_k3.py. Usage: python axis_rule_k3_m4.py D"""
import sys, itertools
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from exact_core import patterns, states, reach
from signature_cells import cross, prim
P = patterns(3)
normals = sorted({prim(cross(u, v)) for u, v in itertools.combinations(P, 2) if any(cross(u, v))})
def rng(n, D, c):
    lo = hi = 0
    for k, v in zip(n, P):
        cv = sum(a * b for a, b in zip(c, v)); a, b = k * cv, (D + 1) * k * cv
        lo += min(a, b); hi += max(a, b)
    return lo, hi
def axis_meet(n, m, D):
    return all(not (rng(n, D, c)[1] < rng(m, D, c)[0] or rng(m, D, c)[1] < rng(n, D, c)[0]) for c in normals)
D = int(sys.argv[1]); M = int(sys.argv[2]) if len(sys.argv) > 2 else 4
S = [s for s in states(3, M) if (sum(s) == M or (len(sys.argv) > 3 and sum(s) > 0))]  # exactly M sources, or all 1..M with a third argument
R = {n: reach(n, D, P) for n in S}
tot = bad = 0; ex = []
for n, m in itertools.combinations(S, 2):
    tot += 1
    if axis_meet(n, m, D) != (not R[n].isdisjoint(R[m])):
        bad += 1; ex.append((n, m))
print(f"K=3 M={M} D={D}: {tot} pairs, {bad} disagreements {ex[:3]}", flush=True)
