"""Radial repair baseline for Adult-56 cross-table query evaluation.

This uses the same transcripts, truth marginals, query metrics, and seeds as
crosstable_query_eval.py, and adds one consistency-preserving radial method.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp import postprocess as pp  # noqa: E402
from historical_confirm import build_dataset, generic_transcript  # noqa: E402
from crosstable_query_eval import (  # noqa: E402
    conditional_tv_joint,
    evaluate_rollups,
    rollup_queries,
    truth_rollups,
)
from radial_repair_qp import affine_project, negative_rho  # noqa: E402

SEEDS = list(range(1001, 1011))


def run_seed(epsilon, seed):
    X, domain, cols, workload = build_dataset("adult")
    n = X.shape[0]
    q, T, true = generic_transcript(X, domain, cols, workload, epsilon, seed)
    solver = FTJMP(cols, domain, workload)

    timings = {}

    t0 = time.perf_counter()
    z0 = affine_project(solver, q, T)
    rho = negative_rho(z0, workload, T)
    uniform = {C: np.full_like(z0[C], T / z0[C].size) for C in workload}
    radial = {
        C: (z0[C] + rho * uniform[C]) / (1.0 + rho)
        for C in workload
    }
    timings["radial"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    simplex = pp.apply_per_table(q, lambda a: pp.simplex_project(a, T))
    timings["simplex"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ft, iters = solver.solve(q, T)
    timings["ftjmp"] = time.perf_counter() - t0

    truth_q = truth_rollups(true, solver)
    methods = {
        "ivw": q,
        "simplex": simplex,
        "radial": radial,
        "ftjmp": ft,
    }
    cond = conditional_tv_joint(
        methods, true, solver, "income>50K", n
    )

    q_norm_sq_over_n2 = sum(
        float(np.sum(q[C] ** 2)) for C in q
    ) / (n * n)
    objective_by_method = {}
    for method, tables in methods.items():
        objective_by_method[method] = sum(
            float(np.sum((tables[C] - q[C]) ** 2)) for C in q
        ) / (n * n)

    radial_ft_distance = float(np.sqrt(sum(
        np.sum((radial[C] - ft[C]) ** 2) for C in q
    ))) / n
    radial_ft_excess = (
        objective_by_method["radial"]
        - objective_by_method["ftjmp"]
        - radial_ft_distance ** 2
    )
    ft_objective = objective_by_method["ftjmp"]
    if ft_objective > 1e-12 * max(1.0, q_norm_sq_over_n2):
        objective_ratio = objective_by_method["radial"] / ft_objective
        ratio_status = "reported"
    else:
        objective_ratio = ""
        ratio_status = "denominator_near_zero"

    rows = []
    for method, tables in methods.items():
        paths = rollup_queries(tables, solver)
        utility = pp.utility(tables, true, n)
        objective_sq = sum(
            float(np.sum((tables[C] - q[C]) ** 2)) for C in q
        )
        overlap = pp.overlap_discrepancies(tables, cols, n)
        row = {
            "epsilon": epsilon,
            "seed": seed,
            "method": method,
            "iters": iters if method == "ftjmp" else "",
            "runtime_s": timings.get(method, ""),
            "mean_l1": utility["mean_l1"],
            "mean_l2": utility["mean_l2"],
            "overlap_max": float(np.max(overlap)) if len(overlap) else 0.0,
            "objective_over_n2": objective_sq / (n * n),
            "rho_after_affine": rho if method == "radial" else "",
            "radial_ft_distance_over_n": (
                radial_ft_distance if method == "radial" else ""
            ),
            "geom_excess_over_n2": (
                radial_ft_excess if method == "radial" else ""
            ),
            "radial_to_ft_objective_ratio": (
                objective_ratio if method == "radial" else ""
            ),
            "ratio_status": ratio_status if method == "radial" else "",
            "min_cell": min(float(np.min(a)) for a in tables.values()),
        }
        row.update(evaluate_rollups(tables, truth_q, paths, n))
        row["cond_tv"] = cond[f"cond_tv_{method}"]
        row["cond_invalid_frac"] = cond[f"invalid_{method}"]
        row["cond_common_coverage"] = cond["cond_common_coverage"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", default="0.1,1.0")
    parser.add_argument("--seeds", default="")
    args = parser.parse_args()
    eps_list = [float(x) for x in args.eps.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else SEEDS

    out = HERE / "results" / "radial_repair_adult.csv"
    fieldnames = [
        "epsilon", "seed", "method", "iters", "runtime_s", "mean_l1",
        "mean_l2", "overlap_max", "objective_over_n2", "rho_after_affine",
        "radial_ft_distance_over_n", "geom_excess_over_n2",
        "radial_to_ft_objective_ratio", "ratio_status", "min_cell",
        "l1_1way", "l1_2way", "dis_1way", "dis_2way",
        "cond_tv", "cond_invalid_frac", "cond_common_coverage",
    ]
    completed = set()
    if out.exists():
        with open(out, newline="") as f:
            for row in csv.DictReader(f):
                completed.add((float(row["epsilon"]), int(row["seed"])))

    write_header = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for eps in eps_list:
            for seed in seeds:
                if (eps, seed) in completed:
                    print(f"skip eps={eps} seed={seed}", flush=True)
                    continue
                rows = run_seed(eps, seed)
                writer.writerows(rows)
                f.flush()
                rad = next(r for r in rows if r["method"] == "radial")
                ft = next(r for r in rows if r["method"] == "ftjmp")
                print(
                    f"eps={eps} seed={seed} "
                    f"radial L1={rad['mean_l1']:.5f} "
                    f"FT L1={ft['mean_l1']:.5f} "
                    f"radial 2way={rad['l1_2way']:.5f} "
                    f"FT 2way={ft['l1_2way']:.5f} "
                    f"rho={rad['rho_after_affine']:.3f}",
                    flush=True,
                )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
