"""Final-release audit for the frozen 90-run NewDS paired protocol.

The paired utility archive evaluates the finite solver candidate.  This script
reruns the same public transcripts at rel=1e-9, reconstructs the affine dual
point, applies the segment mixture and finite-precision serialization step, and
records utility and feasibility after the final release gate.

No solver array is cached by the frozen JSONL archive, so q, eta, and tables are
regenerated in each process.  Only scalar audit rows are persisted.
"""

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
UPSTREAM = CHAT_ROOT / "tens_daderp"

os.environ.setdefault("AIM_DADERP_PATH", str(UPSTREAM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import (  # noqa: E402
    apply_per_table,
    simplex_project,
    utility,
)
from newds_transcript import run_newds  # noqa: E402
from radial_repair_qp import affine_project, negative_rho  # noqa: E402
from release_repair_audit import (  # noqa: E402
    clip_and_reconcile,
    flatten_diff_norm,
    min_cell,
    negative_count,
    overlap_max,
    reconstruct_from_eta,
    release_mix,
    total_error_max,
    validate_release,
)

OUTPUT_CSV = HERE / "results" / "release_repair_newds_rel1e9.csv"

FIELDNAMES = [
    "dataset", "epsilon", "seed", "n", "T", "K", "total_cells",
    "iterations", "solver_rel", "solve_s", "reconstruct_s", "repair_s",
    "delta_rec", "rho_eta", "lambda_mix", "clip_negative_mass",
    "clip_correction_l2", "clip_status",
    "mean_l1_solver", "mean_l2_solver",
    "mean_l1_affine", "mean_l2_affine",
    "mean_l1_release", "mean_l2_release",
    "mean_l1_simplex", "mean_l2_simplex",
    "mean_l1_radial", "mean_l2_radial",
    "utility_l1_delta_release_minus_solver",
    "utility_l1_delta_release_minus_affine",
    "movement_mean_l1_over_n", "movement_max_table_l1_over_n",
    "overlap_solver", "overlap_affine", "overlap_release",
    "overlap_l1_release", "overlap_gate_scale", "overlap_gate_score",
    "overlap_l1_over_n_release",
    "total_error_solver", "total_error_affine", "total_error_release",
    "min_solver", "min_affine", "min_release",
    "negative_cells_solver", "negative_cells_affine",
    "negative_cells_release", "nonnegative_cell_ratio_release",
    "release_accepted", "release_failure_reasons",
    "release_overlap_tol", "release_total_rel_tol", "total_error_rel",
    "solver_beats_simplex", "release_beats_simplex",
    "solver_beats_radial", "release_beats_radial",
    "simplex_win_direction_changed", "radial_win_direction_changed",
]


def table_movement_l1(tables_a, tables_b, n):
    values = [
        float(np.sum(np.abs(np.asarray(tables_a[C]) - np.asarray(tables_b[C])))) / n
        for C in tables_a
    ]
    return float(np.mean(values)), float(np.max(values))


def feasibility_counts(tables, T, cols, n):
    return {
        "overlap": overlap_max(tables, cols, n),
        "total_error": total_error_max(tables, T),
        "min_cell": min_cell(tables),
        "negative_cells": negative_count(tables),
    }


def evaluate_run(dataset, epsilon, seed, solver_rel=1e-9):
    transcript = run_newds(dataset, epsilon, seed)
    cols = transcript["cols"]
    domain = transcript["domain"]
    workload = transcript["workload"]
    q = transcript["ivw"]
    true = transcript["true"]
    n = transcript["n"]
    T = transcript["T"]

    solver = FTJMP(cols, domain, workload)

    t0 = time.perf_counter()
    z_solver, iterations, eta = solver.solve(
        q, T, rel=solver_rel, return_eta=True
    )
    solve_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    z_affine, eta_hat, _ = reconstruct_from_eta(solver, q, eta, T)
    reconstruct_s = time.perf_counter() - t0
    delta_rec = flatten_diff_norm(z_solver, z_affine)

    t0 = time.perf_counter()
    z_mixed, rho_eta, lambda_mix, _ = release_mix(z_affine, workload, T)
    (
        z_release,
        clip_negative_mass,
        clip_correction_l2,
        clip_status,
    ) = clip_and_reconcile(z_mixed, solver, T)
    repair_s = time.perf_counter() - t0

    # Independent one-shot radial baseline from the affine projection of q.
    z0 = affine_project(solver, q, T)
    rho0 = negative_rho(z0, workload, T)
    uniform = {
        C: np.full_like(z0[C], T / z0[C].size, dtype=float)
        for C in workload
    }
    z_radial = {
        C: (z0[C] + rho0 * uniform[C]) / (1.0 + rho0)
        for C in workload
    }
    z_simplex = apply_per_table(q, lambda a: simplex_project(a, T))

    utility_solver = utility(z_solver, true, n)
    utility_affine = utility(z_affine, true, n)
    utility_release = utility(z_release, true, n)
    utility_simplex = utility(z_simplex, true, n)
    utility_radial = utility(z_radial, true, n)

    movement_mean, movement_max = table_movement_l1(
        z_release, z_solver, n
    )
    solver_feas = feasibility_counts(z_solver, T, cols, n)
    affine_feas = feasibility_counts(z_affine, T, cols, n)
    release_gate = validate_release(z_release, cols, T)
    overlap_n_release = overlap_max(z_release, cols, n)

    solver_beats_simplex = (
        utility_solver["mean_l1"] < utility_simplex["mean_l1"]
    )
    release_beats_simplex = (
        utility_release["mean_l1"] < utility_simplex["mean_l1"]
    )
    solver_beats_radial = (
        utility_solver["mean_l1"] < utility_radial["mean_l1"]
    )
    release_beats_radial = (
        utility_release["mean_l1"] < utility_radial["mean_l1"]
    )
    total_cells = int(sum(np.asarray(a).size for a in z_release.values()))

    row = {
        "dataset": dataset,
        "epsilon": epsilon,
        "seed": seed,
        "n": n,
        "T": T,
        "K": len(workload),
        "total_cells": total_cells,
        "iterations": int(iterations),
        "solver_rel": solver_rel,
        "solve_s": solve_s,
        "reconstruct_s": reconstruct_s,
        "repair_s": repair_s,
        "delta_rec": delta_rec,
        "rho_eta": rho_eta,
        "lambda_mix": lambda_mix,
        "clip_negative_mass": clip_negative_mass,
        "clip_correction_l2": clip_correction_l2,
        "clip_status": clip_status,
        "mean_l1_solver": utility_solver["mean_l1"],
        "mean_l2_solver": utility_solver["mean_l2"],
        "mean_l1_affine": utility_affine["mean_l1"],
        "mean_l2_affine": utility_affine["mean_l2"],
        "mean_l1_release": utility_release["mean_l1"],
        "mean_l2_release": utility_release["mean_l2"],
        "mean_l1_simplex": utility_simplex["mean_l1"],
        "mean_l2_simplex": utility_simplex["mean_l2"],
        "mean_l1_radial": utility_radial["mean_l1"],
        "mean_l2_radial": utility_radial["mean_l2"],
        "utility_l1_delta_release_minus_solver": (
            utility_release["mean_l1"] - utility_solver["mean_l1"]
        ),
        "utility_l1_delta_release_minus_affine": (
            utility_release["mean_l1"] - utility_affine["mean_l1"]
        ),
        "movement_mean_l1_over_n": movement_mean,
        "movement_max_table_l1_over_n": movement_max,
        "overlap_solver": solver_feas["overlap"],
        "overlap_affine": affine_feas["overlap"],
        "overlap_release": release_gate["overlap_gate_after"],
        "overlap_l1_release": release_gate["overlap_l1_after"],
        "overlap_gate_scale": release_gate["overlap_gate_scale"],
        "overlap_gate_score": release_gate["overlap_gate_after"],
        "overlap_l1_over_n_release": overlap_n_release,
        "total_error_solver": solver_feas["total_error"],
        "total_error_affine": affine_feas["total_error"],
        "total_error_release": release_gate["total_error_after"],
        "min_solver": solver_feas["min_cell"],
        "min_affine": affine_feas["min_cell"],
        "min_release": release_gate["min_after"],
        "negative_cells_solver": solver_feas["negative_cells"],
        "negative_cells_affine": affine_feas["negative_cells"],
        "negative_cells_release": release_gate["negative_cells_after"],
        "nonnegative_cell_ratio_release": (
            1.0 - release_gate["negative_cells_after"] / total_cells
        ),
        "solver_beats_simplex": int(solver_beats_simplex),
        "release_beats_simplex": int(release_beats_simplex),
        "solver_beats_radial": int(solver_beats_radial),
        "release_beats_radial": int(release_beats_radial),
        "simplex_win_direction_changed": int(
            solver_beats_simplex != release_beats_simplex
        ),
        "radial_win_direction_changed": int(
            solver_beats_radial != release_beats_radial
        ),
    }
    row.update(release_gate)
    return row


def existing_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {
            (r["dataset"], str(r["epsilon"]), int(r["seed"]))
            for r in csv.DictReader(handle)
        }


def append_row(path, row):
    write_header = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in FIELDNAMES})
        handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["nltcs", "salary", "titanic"])
    parser.add_argument("--epsilons", nargs="+", type=float,
                        default=[0.1, 1.0, 4.0])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1011)))
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--solver-rel", type=float, default=1e-9)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = existing_keys(args.output)

    for dataset in args.datasets:
        for epsilon in args.epsilons:
            for seed in args.seeds:
                key = (dataset, str(epsilon), seed)
                if key in done:
                    print(f"skip {key}", flush=True)
                    continue
                row = evaluate_run(dataset, epsilon, seed, args.solver_rel)
                append_row(args.output, row)
                done.add(key)
                print(
                    f"{dataset} eps={epsilon} seed={seed} "
                    f"dL1={row['utility_l1_delta_release_minus_solver']:.3e} "
                    f"ov={row['overlap_release']:.2e} "
                    f"tot={row['total_error_release']:.2e} "
                    f"neg={row['negative_cells_release']} "
                    f"accepted={row['release_accepted']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
