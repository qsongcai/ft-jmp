"""Regression tests for the FT-JMP solver against the independent verifier.

Scenarios:
  S1 equal-size connected tables, valid input must be returned unchanged
  S2 unequal-size connected tables (3-way and 2-way)
  S3 disconnected region graph (two components)
  S4 negative-cell repair: non-negativity, per-table totals, and overlap
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP
from kkt_verifier import verify

T = 100.0
TOL = 1e-7


def joint_tables(cols, domain, workload, rng):
    full_shape = tuple(domain[a] for a in cols)
    p = rng.dirichlet(np.ones(int(np.prod(full_shape))))
    joint = (T * p).reshape(full_shape)
    tables = {}
    for C in workload:
        keep = [i for i, a in enumerate(cols) if a in C]
        axes = tuple(i for i in range(len(cols)) if i not in keep)
        tables[frozenset(C)] = joint.sum(axis=axes)
    return tables


def run_case(name, cols, domain, workload, rng, perturb=False):
    q = joint_tables(cols, domain, [frozenset(C) for C in workload], rng)
    if perturb:
        # create negative cells while keeping each table's total at T
        target = frozenset(workload[0])
        v = q[target].reshape(-1)
        v[0] -= 40
        v[1] += 40
        v[2] -= 25
        v[3] += 25
    solver = FTJMP(cols, domain, [frozenset(C) for C in workload])
    z, iters = solver.solve(q, T, max_iter=50000, tol=1e-11)
    report, _ = verify(cols, domain, [frozenset(C) for C in workload],
                       T, z, q, verbose=False)

    if not perturb:
        unchanged = max(np.max(np.abs(z[frozenset(C)] - q[frozenset(C)]))
                        for C in workload)
    else:
        unchanged = np.nan

    checks = {
        "total": report["max_total_error"] < TOL,
        "overlap": report["max_overlap_error"] < TOL,
        "nonneg": report["max_nonneg_violation"] < TOL,
        "stationarity": report["stationarity_residual"] < TOL,
        "dual_sign": report["dual_sign_violation"] < TOL,
        "complementarity": report["complementarity_residual"] < TOL,
        "gap": abs(report["gap_over_T2"]) < TOL,
    }
    if not perturb:
        checks["unchanged"] = unchanged < TOL

    print(f"[{name}] iters={iters} valid_unchanged="
          f"{('%.2e' % unchanged) if not perturb else 'n/a'}")
    for k, ok in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {k}")
    assert all(checks.values()), f"{name} failed"
    return report


def main():
    rng = np.random.default_rng(2026)

    # S1 equal-size connected
    run_case("S1 equal connected",
             ["A", "B", "C"],
             {"A": 2, "B": 2, "C": 3},
             [["A", "B"], ["A", "C"]], rng)

    # S2 unequal-size connected (3-way + 2-way)
    run_case("S2 unequal connected",
             ["A", "B", "C", "D"],
             {"A": 2, "B": 3, "C": 2, "D": 4},
             [["A", "B", "C"], ["A", "D"]], rng)

    # S3 disconnected graph
    run_case("S3 disconnected",
             ["A", "B", "C", "D"],
             {"A": 2, "B": 2, "C": 2, "D": 2},
             [["A", "B"], ["C", "D"]], rng)

    # S4 negative-cell repair
    run_case("S4 negative repair",
             ["A", "B", "C"],
             {"A": 2, "B": 2, "C": 3},
             [["A", "B"], ["A", "C"]], rng, perturb=True)

    # S5 cyclic region graph (triangle)
    run_case("S5 cyclic triangle",
             ["A", "B", "C"],
             {"A": 2, "B": 3, "C": 2},
             [["A", "B"], ["B", "C"], ["A", "C"]], rng)

    print("\nAll regression tests passed.")


if __name__ == "__main__":
    main()
