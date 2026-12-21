"""Radial repair baseline on a Loans transcript at a selected K."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
CHAT_ROOT = HERE.parents[1]
DEFAULT_EXP_DIR = CHAT_ROOT / "exp_ftjmp"
DEFAULT_UPSTREAM = CHAT_ROOT / "tens_daderp"

UPSTREAM = Path(os.environ.setdefault(
    "AIM_DADERP_PATH", str(DEFAULT_UPSTREAM)))
EXP_DIR = Path(os.environ.setdefault(
    "FTJMP_LOANS_DATA_DIR", str(DEFAULT_EXP_DIR)))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import (  # noqa: E402
    apply_per_table,
    overlap_discrepancies,
    simplex_project,
    utility,
)
from radial_repair_qp import affine_project, negative_rho  # noqa: E402

from loans_transcript import run_loans_transcript  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--K", type=int, default=128)
    args = parser.parse_args()

    tr = run_loans_transcript(args.epsilon, args.seed, K=args.K)
    cols, domain, workload = tr["cols"], tr["domain"], tr["workload"]
    q, true, n, T = tr["ivw"], tr["true"], tr["n"], tr["T"]
    solver = FTJMP(cols, domain, workload)
    rows = []

    def record(method, tables, runtime, iters=None, rho=None):
        m = utility(tables, true, n)
        ov = overlap_discrepancies(tables, cols, n)
        objective = sum(
            float(np.sum((tables[C] - q[C]) ** 2)) for C in q
        )
        rows.append({
            "K": args.K,
            "epsilon": args.epsilon,
            "seed": args.seed,
            "method": method,
            "runtime_s": runtime,
            "iterations": iters,
            "mean_l1": m["mean_l1"],
            "mean_l2": m["mean_l2"],
            "overlap_max": float(np.max(ov)) if len(ov) else 0.0,
            "objective_over_n2": objective / (n * n),
            "rho_after_affine": rho,
            "min_cell": min(float(np.min(a)) for a in tables.values()),
            "max_total_error": max(
                abs(float(a.sum()) - T) for a in tables.values()
            ),
        })

    t0 = time.perf_counter()
    q0 = affine_project(solver, q, T)
    record("IVW_affine", q0, time.perf_counter() - t0)

    t0 = time.perf_counter()
    simplex = apply_per_table(q, lambda a: simplex_project(a, T))
    record("simplex", simplex, time.perf_counter() - t0)

    t0 = time.perf_counter()
    z0 = affine_project(solver, q, T)
    rho = negative_rho(z0, workload, T)
    uniform = {C: np.full_like(z0[C], T / z0[C].size) for C in workload}
    radial = {
        C: (z0[C] + rho * uniform[C]) / (1.0 + rho)
        for C in workload
    }
    record("radial_uniform_mix", radial, time.perf_counter() - t0, rho=rho)

    t0 = time.perf_counter()
    ft, iters = solver.solve(q, T)
    record("FTJMP", ft, time.perf_counter() - t0, iters=int(iters))

    radial_row = next(r for r in rows if r["method"] == "radial_uniform_mix")
    ft_row = next(r for r in rows if r["method"] == "FTJMP")
    radial_ft_distance = float(np.sqrt(sum(
        np.sum((radial[C] - ft[C]) ** 2) for C in q
    ))) / n
    geom_excess = (
        radial_row["objective_over_n2"]
        - ft_row["objective_over_n2"]
        - radial_ft_distance ** 2
    )
    q_norm_sq_over_n2 = sum(float(np.sum(q[C] ** 2)) for C in q) / n**2
    if ft_row["objective_over_n2"] > 1e-12 * max(1.0, q_norm_sq_over_n2):
        objective_ratio = (
            radial_row["objective_over_n2"]
            / ft_row["objective_over_n2"]
        )
        ratio_status = "reported"
    else:
        objective_ratio = ""
        ratio_status = "denominator_near_zero"
    radial_row.update({
        "radial_ft_distance_over_n": radial_ft_distance,
        "geom_excess_over_n2": geom_excess,
        "radial_to_ft_objective_ratio": objective_ratio,
        "ratio_status": ratio_status,
    })

    out = HERE / "results" / "radial_repair_loans.csv"
    fields = list(rows[0].keys())
    fields.extend([
        "radial_ft_distance_over_n",
        "geom_excess_over_n2",
        "radial_to_ft_objective_ratio",
        "ratio_status",
    ])
    for row in rows:
        for field in fields:
            row.setdefault(field, "")
    write_header = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerows(rows)

    for r in rows:
        print(
            f"{r['method']:20s} L1={r['mean_l1']:.5f} "
            f"L2={r['mean_l2']:.5f} ov={r['overlap_max']:.2e} "
            f"obj/n2={r['objective_over_n2']:.5f} "
            f"time={r['runtime_s']:.2f}s"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
