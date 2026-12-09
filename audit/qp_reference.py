"""Independent high-precision sparse QP reference for FT-JMP.

The reference is built and solved with generic, off-the-shelf solvers, fully
separate from the matrix-free production path:

  * CLARABEL: interior-point conic solver, tight tolerances (primary),
  * SCS:      operator splitting run at high accuracy (second cross-check).

Both solve the explicit sparse program
    min 1/2||z-q||^2  s.t. A z = b, z >= 0
where A and b come from ExplicitModel. We then compare each reference against
the matrix-free FTJMP solution in vector distance, objective, and residuals.
"""
import os
import sys
import time

import numpy as np
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP
from explicit_model import ExplicitModel
from regression_tests import joint_tables

T = 100.0
AGREE_TOL = 1e-6


def solve_reference(model, qv, solver):
    z = cp.Variable(model.d)
    constraints = [model.A @ z == model.b, z >= 0]
    problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(z - qv)), constraints)
    if solver == "CLARABEL":
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11,
                      tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=200000)
    elif solver == "SCS":
        problem.solve(solver=cp.SCS, eps=1e-10, max_iters=200000)
    else:
        raise ValueError(solver)
    return z.value, problem.value


def scenarios(rng):
    base = [
        ("S1 equal", ["A", "B", "C"], {"A": 2, "B": 2, "C": 3},
         [["A", "B"], ["A", "C"]], "none"),
        ("S2 unequal", ["A", "B", "C", "D"],
         {"A": 2, "B": 3, "C": 2, "D": 4},
         [["A", "B", "C"], ["A", "D"]], "none"),
        ("S3 disconnected", ["A", "B", "C", "D"],
         {"A": 2, "B": 2, "C": 2, "D": 2},
         [["A", "B"], ["C", "D"]], "none"),
        ("S4 negative", ["A", "B", "C"], {"A": 2, "B": 2, "C": 3},
         [["A", "B"], ["A", "C"]], "negative"),
        ("S5 cyclic", ["A", "B", "C"], {"A": 2, "B": 3, "C": 2},
         [["A", "B"], ["B", "C"], ["A", "C"]], "none"),
    ]
    out = []
    for name, cols, dom, wl, kind in base:
        wl_f = [frozenset(x) for x in wl]
        q = joint_tables(cols, dom, wl_f, rng)
        if kind == "negative":
            v = q[wl_f[0]].reshape(-1)
            v[0] -= 40
            v[1] += 40
            v[2] -= 25
            v[3] += 25
        out.append((name, cols, dom, wl_f, q))

    # S6 DP-like Gaussian noise on a consistent connected table group
    cols = ["A", "B", "C"]
    dom = {"A": 2, "B": 3, "C": 2}
    wl_f = [frozenset(x) for x in [["A", "B"], ["A", "C"]]]
    q = joint_tables(cols, dom, wl_f, rng)
    sigma = 0.12 * T
    for C in wl_f:
        q[C] = q[C] + rng.normal(0.0, sigma, size=q[C].shape)
    out.append(("S6 DP-noise", cols, dom, wl_f, q))
    return out


def main():
    rng = np.random.default_rng(77)
    results = []
    for name, cols, dom, wl, q in scenarios(rng):
        model = ExplicitModel(cols, dom, wl, T)
        qv = model.flatten(q)

        t0 = time.perf_counter()
        z_ft, iters = FTJMP(cols, dom, wl).solve(q, T, tol=1e-11)
        t_ft = time.perf_counter() - t0
        zft = model.flatten(z_ft)
        obj_ft = 0.5 * np.sum((zft - qv) ** 2)

        refs = {}
        for solver in ("CLARABEL", "SCS"):
            zref, obj_ref = solve_reference(model, qv, solver)
            refs[solver] = (zref, obj_ref)

        row = {"scenario": name, "cells": model.d, "ft_iters": iters,
               "ft_time_s": t_ft, "obj_ft": obj_ft}
        for solver, (zref, obj_ref) in refs.items():
            row[f"diff_{solver}"] = float(np.max(np.abs(zft - zref)))
            row[f"objdiff_{solver}"] = abs(obj_ft - obj_ref)
            res = model.primal_residuals(zref)
            row[f"ref_nonneg_{solver}"] = res["max_nonneg_violation"]
        results.append(row)

        ok = (row["diff_CLARABEL"] < AGREE_TOL and row["diff_SCS"] < AGREE_TOL
              and row["objdiff_CLARABEL"] < AGREE_TOL
              and row["objdiff_SCS"] < AGREE_TOL)
        print(f"[{name}] cells={model.d} ft_iters={iters} "
              f"max|zft-zClarabel|={row['diff_CLARABEL']:.2e} "
              f"max|zft-zSCS|={row['diff_SCS']:.2e} "
              f"objdiff=({row['objdiff_CLARABEL']:.1e},"
              f"{row['objdiff_SCS']:.1e}) {'PASS' if ok else 'FAIL'}")
        assert ok, f"{name} disagreement"

    print("\nAll matrix-free solutions agree with both independent QP "
          "solvers.")
    return results


if __name__ == "__main__":
    main()
