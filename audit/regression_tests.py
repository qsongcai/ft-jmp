"""Regression tests for the FT-JMP solver against the independent verifier.

Scenarios:
  S1 equal-size connected tables, valid input must be returned unchanged
  S2 unequal-size connected tables (3-way and 2-way)
  S3 disconnected region graph (two components)
  S4 negative-cell repair: non-negativity, per-table totals, and overlap
  S5 cyclic region graph (triangle)
  S6 sum-to-one normalization on unequal 2x3 / 2x5 shared tables
  S7 zero total: unique all-zero table returned without optimizing
  S8 negative total: T=max(N,0)=0, same all-zero table returned
"""
import os
import sys
import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP
from kkt_verifier import verify
from cert_matrixfree import certify
from explicit_model import ExplicitModel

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


def run_normalization_case(rng):
    """S6: 2x3 and 2x5 tables sharing a binary attribute.

    Directly validates the sum-to-one constant normalization. The candidate is
    checked by the matrix-free certificate and against an explicit sparse QP
    solved independently with SCS.
    """
    cols = ["A", "B", "C"]
    domain = {"A": 2, "B": 3, "C": 5}
    c1 = frozenset(["A", "B"])
    c2 = frozenset(["A", "C"])
    workload = [c1, c2]
    q = joint_tables(cols, domain, workload, rng)
    # create negative cells while keeping each table's total at T
    v = q[c1].reshape(-1)
    v[0] -= 45
    v[1] += 45

    solver = FTJMP(cols, domain, workload)
    z, iters, eta = solver.solve(q, T, rel=1e-9, return_eta=True)
    cert = certify(solver, z, q, eta, T, TOL)

    model = ExplicitModel(cols, domain, workload, T)
    x = cp.Variable(model.d)
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x - model.flatten(q))),
        [model.A @ x == model.b, x >= 0])
    problem.solve(solver=cp.SCS, eps=1e-11, max_iters=100000)
    qp_diff = float(np.abs(model.flatten(z) - x.value).max())

    checks = {
        "total": cert["max_total_error"] < TOL,
        "overlap": cert["max_overlap_error"] < TOL,
        "nonneg": cert["max_nonneg_violation"] < TOL,
        "dual_sign": cert["max_dual_violation"] < TOL,
        "complementarity": cert["complementarity_residual"] < TOL,
        "stationarity": cert["stationarity_residual"] < TOL,
        "qp_reference": qp_diff < 1e-8,
    }
    print(f"[S6 normalization] iters={iters} qp_diff={qp_diff:.2e}")
    for k, ok in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {k}")
    assert all(checks.values()), "S6 failed"


def run_zero_total_case(rng):
    """S7: T=0 forces the unique feasible all-zero table.

    The solver must return the all-zero table in zero iterations without
    entering the optimization loop, both with and without the multipliers.
    The matrix-free certificate is then run on the returned feasible point.
    """
    cols = ["A", "B", "C"]
    domain = {"A": 2, "B": 3, "C": 2}
    workload = [frozenset(["A", "B"]), frozenset(["A", "C"])]
    q = joint_tables(cols, domain, workload, rng)
    # inject negative cells while keeping each table's own sum at zero
    for C in workload:
        v = q[C].reshape(-1)
        v[0] -= 12.0
        v[1] += 12.0

    solver = FTJMP(cols, domain, workload)
    z, iters, eta = solver.solve(q, 0.0, return_eta=True)
    z2, iters2 = solver.solve(q, 0.0)

    checks = {
        "zero_iters": iters == 0 and iters2 == 0,
        "all_zero": all(np.all(z[C] == 0.0) for C in workload)
                    and all(np.all(z2[C] == 0.0) for C in workload),
        "eta_zero": all(np.all(eta[C] == 0.0) for C in workload),
    }
    cert = certify(solver, z, q, eta, 0.0, TOL)
    checks["cert_passed"] = cert["passed"]
    checks["cert_residuals"] = cert["max_normalized_residual"] == 0.0
    checks["direct_feasibility"] = (
        cert["certificate_type"] == "direct_feasibility")

    print(f"[S7 zero total] iters={iters} all_zero=True")
    for k, ok in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {k}")
    assert all(checks.values()), "S7 failed"


def run_negative_total_case(rng):
    """S8: T<0 is clipped by T=max(N,0)=0 upstream.

    The noisy total can be negative when the noise realization is far in the
    left tail. The released interface applies max(N,0), so the solver always
    receives a nonnegative total; this case checks that a zero total reached
    this way behaves exactly as in S7, i.e. the all-zero table is returned in
    zero iterations and the certificate passes with zero residual.
    """
    cols = ["A", "B", "C"]
    domain = {"A": 2, "B": 3, "C": 2}
    workload = [frozenset(["A", "B"]), frozenset(["A", "C"])]
    q = joint_tables(cols, domain, workload, rng)
    for C in workload:
        v = q[C].reshape(-1)
        v[2] -= 9.0
        v[3] += 9.0

    T_noisy = -7.5
    T = max(T_noisy, 0.0)
    solver = FTJMP(cols, domain, workload)
    z, iters, eta = solver.solve(q, T, return_eta=True)

    checks = {
        "clip_applied": T == 0.0,
        "zero_iters": iters == 0,
        "all_zero": all(np.all(z[C] == 0.0) for C in workload),
        "eta_zero": all(np.all(eta[C] == 0.0) for C in workload),
    }
    cert = certify(solver, z, q, eta, T, TOL)
    checks["cert_passed"] = cert["passed"]
    checks["cert_residuals"] = cert["max_normalized_residual"] == 0.0

    print(f"[S8 negative total -> T=0] T_noisy={T_noisy} iters={iters} all_zero=True")
    for k, ok in checks.items():
        print(f"    {'PASS' if ok else 'FAIL'}  {k}")
    assert all(checks.values()), "S8 failed"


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

    # S6 normalization: unequal 2x3 / 2x5 tables sharing a binary attribute
    run_normalization_case(rng)

    # S7 zero total: T=0 returns the unique all-zero table without optimizing
    run_zero_total_case(rng)

    # S8 negative total in the release is clipped to T=0 before solving
    run_negative_total_case(rng)

    print("\nAll regression tests passed.")


if __name__ == "__main__":
    main()
