"""Triangle realizability: Fourier interval test versus the realizability LP.

For three binary variables, the pairwise marginals fix every Fourier
coefficient except the degree-three parameter c. Each joint cell is written as
B(x) + s(x) c, so the eight non-negativity constraints define an interval
[c_min, c_max]. The table group is globally realizable if and only if this
interval is nonempty. The eight-cell realizability LP provides an independent
gold standard.
"""
import os
import sys

import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import AUDIT_RESULTS


def interval_from_marginals(m, e):
    """m=(m1,m2,m3) single means, e=(e12,e23,e31) pair correlations in +/-1."""
    spins = (-1.0, 1.0)
    lower, upper = [], []
    for s1 in spins:
        for s2 in spins:
            for s3 in spins:
                base = (1.0 + s1 * m[0] + s2 * m[1] + s3 * m[2]
                        + s1 * s2 * e[0] + s2 * s3 * e[1] + s3 * s1 * e[2]) / 8.0
                sign = s1 * s2 * s3 / 8.0
                bound = -base / sign
                if sign > 0:
                    lower.append(bound)
                else:
                    upper.append(bound)
    return max(lower), min(upper)


def lp_from_marginals(m, e):
    """Realizability LP over eight joint cells."""
    p = cp.Variable(8, nonneg=True)
    cons = [cp.sum(p) == 1]

    def idx(s1, s2, s3):
        return 4 * (s1 < 0) + 2 * (s2 < 0) + (s3 < 0)

    spins = (-1, 1)
    # pair means expressed in 0/1 cell indexing
    for s1 in spins:
        for s2 in spins:
            target = (1 + s1 * m[0] + s2 * m[1] + s1 * s2 * e[0]) / 4.0
            cons.append(cp.sum([p[idx(s1, s2, s3)] for s3 in spins]) == target)
    for s2 in spins:
        for s3 in spins:
            target = (1 + s2 * m[1] + s3 * m[2] + s2 * s3 * e[1]) / 4.0
            cons.append(cp.sum([p[idx(s1, s2, s3)] for s1 in spins]) == target)
    for s3 in spins:
        for s1 in spins:
            target = (1 + s3 * m[2] + s1 * m[0] + s3 * s1 * e[2]) / 4.0
            cons.append(cp.sum([p[idx(s1, s2, s3)] for s2 in spins]) == target)
    problem = cp.Problem(cp.Minimize(0), cons)
    problem.solve(solver=cp.CLARABEL)
    return problem.status in ("optimal", "optimal_inaccurate")


def marginals_to_me(pAB, pBC, pCA):
    """0/1 pairwise tables to +/-1 means and correlations."""
    m = [2 * p[1, :].sum() - 1 for p in (pAB, pBC, pCA)]
    e12 = 1 - 2 * (pAB[0, 1] + pAB[1, 0])
    e23 = 1 - 2 * (pBC[0, 1] + pBC[1, 0])
    e31 = 1 - 2 * (pCA[0, 1] + pCA[1, 0])
    return m, [e12, e23, e31]


def main():
    rows = []
    # anti-correlated counterexample, known infeasible
    anti = np.array([[0.0, 0.5], [0.5, 0.0]])
    m, e = marginals_to_me(anti, anti, anti)
    c_min, c_max = interval_from_marginals(m, e)
    lp = lp_from_marginals(m, e)
    interval_ok = c_min <= c_max
    print(f"counterexample: c_min={c_min:.3f} c_max={c_max:.3f} "
          f"interval_nonempty={interval_ok} lp_feasible={lp}")
    rows.append(("anti_correlated", interval_ok, lp))

    # independent uniform point, feasible
    uni = np.array([[0.25, 0.25], [0.25, 0.25]])
    m, e = marginals_to_me(uni, uni, uni)
    c_min, c_max = interval_from_marginals(m, e)
    lp = lp_from_marginals(m, e)
    interval_ok = c_min <= c_max
    print(f"uniform point: c_min={c_min:.3f} c_max={c_max:.3f} "
          f"interval_nonempty={interval_ok} lp_feasible={lp}")
    rows.append(("uniform", interval_ok, lp))

    # random cross-check on the symmetric family used in the manuscript
    rng = np.random.default_rng(0)
    agree = 0
    for _ in range(2000):
        corr = rng.uniform(-1, 1, size=3)
        pairs = []
        for k in range(3):
            p01 = (1 - corr[k]) / 4
            pairs.append(np.array([[0.5 - p01, p01], [p01, 0.5 - p01]]))
        mm, ee = marginals_to_me(*pairs)
        lo, hi = interval_from_marginals(mm, ee)
        if (lo <= hi) == lp_from_marginals(mm, ee):
            agree += 1
    print(f"random 2000: interval-vs-LP agreement {agree}/2000")

    out = AUDIT_RESULTS / "triangle_realizability.csv"
    with open(out, "w") as f:
        f.write("check,interval_test,lp_test\n")
        for name, i_test, l_test in rows:
            f.write(f"{name},{i_test},{l_test}\n")
        f.write(f"random_2000_agreement,{agree}/2000,\n")
    print("saved", out)


if __name__ == "__main__":
    main()
