"""Per-seed audit of the uniform synthetic group.

Reviewer request (round 4, major point 1): the claim that the two methods give
the same mean L1 on the uniform synthetic group must be supported per seed, not
by a single transcript. For each of the three budgets and ten seeds this script
records

  negative cells and negative mass of the IVW input,
  the minimum cell of the input,
  the mean L1 difference between FT-JMP and per-table simplex,
  the cell-wise maximum difference between the two outputs,
  whether the FT-JMP output equals the input up to rounding.

Output: audit/results/uniform_seed_check.json
"""
import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import AUDIT_RESULTS  # noqa: E402

sys.path.insert(0, os.path.dirname(HERE))

import historical_confirm as hc  # noqa: E402
from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp import postprocess as pp  # noqa: E402


def main():
    X, domain, cols, workload = hc.build_dataset("uniform")
    rows = []
    for eps in (0.1, 1.0, 4.0):
        for seed in range(1001, 1011):
            ivw, T, true = hc.generic_transcript(
                X, domain, cols, workload, eps, seed)
            allc = np.concatenate([ivw[C].reshape(-1) for C in workload])
            neg = allc[allc < 0]
            neg_mass = float(np.abs(neg).sum() / T) if T > 0 else float("nan")
            solver = FTJMP(cols, domain, workload)
            z, iters = solver.solve(ivw, T)
            simp = pp.apply_per_table(ivw, lambda a: pp.simplex_project(a, T))
            nrm = hc.true_n(true, cols, "uniform")
            u_ft = pp.utility(z, true, nrm)["mean_l1"]
            u_sp = pp.utility(simp, true, nrm)["mean_l1"]
            dmax = max(float(np.abs(z[C] - simp[C]).max()) for C in workload)
            dmax_in = max(float(np.abs(z[C] - ivw[C]).max()) for C in workload)
            rows.append({
                "epsilon": eps,
                "seed": seed,
                "T": float(T),
                "n_cells": int(allc.size),
                "neg_cells": int(neg.size),
                "neg_mass": neg_mass,
                "min_cell": float(allc.min()),
                "ft_mean_l1": float(u_ft),
                "simplex_mean_l1": float(u_sp),
                "diff": float(u_ft - u_sp),
                "max_abs_ft_vs_simplex": dmax,
                "max_abs_ft_vs_input": dmax_in,
                "iters": int(iters),
            })
            print("eps=%.1f seed=%d neg=%d negmass=%.3e diff=%.3e dmax=%.3e"
                  % (eps, seed, neg.size, neg_mass, u_ft - u_sp, dmax))

    summary = {
        "rows": rows,
        "per_budget": {},
        "all_seeds": {
            "runs": len(rows),
            "max_neg_cells": max(r["neg_cells"] for r in rows),
            "max_neg_mass": max(r["neg_mass"] for r in rows),
            "max_abs_diff": max(abs(r["diff"]) for r in rows),
            "max_abs_diff_rel": max(abs(r["diff"]) / r["simplex_mean_l1"]
                                    for r in rows),
            "max_abs_ft_vs_simplex": max(r["max_abs_ft_vs_simplex"] for r in rows),
            "max_abs_ft_vs_input": max(r["max_abs_ft_vs_input"] for r in rows),
        },
    }
    for eps in (0.1, 1.0, 4.0):
        sub = [r for r in rows if r["epsilon"] == eps]
        summary["per_budget"][str(eps)] = {
            "runs": len(sub),
            "neg_cells": [r["neg_cells"] for r in sub],
            "max_neg_mass": max(r["neg_mass"] for r in sub),
            "max_abs_diff": max(abs(r["diff"]) for r in sub),
            "max_abs_ft_vs_simplex": max(r["max_abs_ft_vs_simplex"] for r in sub),
        }
    out = AUDIT_RESULTS / "uniform_seed_check.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["all_seeds"], indent=2))
    print("written", out)


if __name__ == "__main__":
    main()
