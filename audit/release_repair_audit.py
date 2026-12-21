"""Release-ready uniform mixing of finite-precision FT-JMP candidates.

The solver output z_eta is retained for convergence, KKT, certificate, and
timing analyses.  This script applies the segment construction from
Supplementary Appendix A.5 to the affine-reconstructed candidate and records
the numerical effect of using the mixed point as a release-ready table.

The mixed point is feasible in exact arithmetic.  It is not a KKT point of the
original projection problem and is not the Euclidean projection over the full
nonnegative feasible set.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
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
sys.path.insert(0, str(UPSTREAM / "src"))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import (  # noqa: E402
    apply_per_table,
    overlap_discrepancies,
    overlap_l1_values,
    simplex_project,
    utility,
)
from radial_repair_qp import affine_project, negative_rho  # noqa: E402

FIELDNAMES = [
    "dataset", "epsilon", "seed", "K", "n", "T", "n_tables", "total_cells",
    "iterations", "solve_s", "reconstruct_s", "repair_s", "delta_rec",
    "eta_min", "rho_eta", "lambda_mix", "clip_tol",
    "clip_negative_mass", "clip_correction_l2", "clip_status",
    "min_before", "min_after",
    "negative_cells_before", "negative_cells_after", "overlap_before",
    "overlap_after", "overlap_l1_after", "overlap_gate_scale",
    "overlap_gate_after", "overlap_l1_over_n_after",
    "total_error_before", "total_error_after",
    "mean_l1_before", "mean_l1_release", "mean_l1_delta",
    "mean_l2_before", "mean_l2_release", "displacement_l2",
    "displacement_over_n", "relative_displacement",
    "uniform_distance_over_n", "release_accepted",
    "release_failure_reasons", "release_overlap_tol",
    "release_total_rel_tol", "total_error_rel",
    "cond_tv_solver", "cond_tv_release",
    "cond_invalid_solver", "cond_invalid_release", "cond_common_coverage",
]


def flatten_norm(tables):
    return float(np.sqrt(sum(
        float(np.sum(np.asarray(a, dtype=float) ** 2)) for a in tables.values()
    )))


def flatten_diff_norm(a, b):
    return float(np.sqrt(sum(
        float(np.sum((np.asarray(a[C], dtype=float)
                      - np.asarray(b[C], dtype=float)) ** 2))
        for C in a
    )))


def min_cell(tables):
    return min(float(np.min(a)) for a in tables.values())


def negative_count(tables):
    return int(sum(int(np.count_nonzero(a < 0.0)) for a in tables.values()))


def overlap_max(tables, cols, n):
    """Benchmark one-/two-way overlap L1 discrepancy divided by true n."""
    values = overlap_discrepancies(tables, cols, n)
    return float(np.max(values)) if len(values) else 0.0


def overlap_l1_max(tables, cols):
    """Maximum raw marginal L1 mismatch over all exact pairwise overlaps."""
    values = overlap_l1_values(tables, cols, max_order=None)
    return float(np.max(values)) if len(values) else 0.0


def release_scale(T):
    return max(1.0, abs(float(T)))


def total_error_max(tables, T):
    return max(abs(float(np.sum(a)) - T) for a in tables.values())


RELEASE_OVERLAP_TOL = 1e-8
RELEASE_TOTAL_REL_TOL = 1e-8


def validate_release(
    tables,
    cols,
    T,
    overlap_tol=RELEASE_OVERLAP_TOL,
    total_rel_tol=RELEASE_TOTAL_REL_TOL,
):
    """Final serialization gate after every clip and rescaling step.

    The gate uses only the released candidate, the released target total T,
    public column metadata, and fixed numerical thresholds.  The offline
    record count n is deliberately not an argument: L1/n diagnostics are
    evaluation metrics rather than release acceptance criteria.
    """
    min_value = min_cell(tables)
    negative_cells = negative_count(tables)
    overlap_l1 = overlap_l1_max(tables, cols)
    gate_scale = release_scale(T)
    overlap_gate = overlap_l1 / gate_scale
    total_abs = total_error_max(tables, T)
    total_rel = total_abs / gate_scale
    all_finite = all(bool(np.all(np.isfinite(a))) for a in tables.values())

    failures = []
    if negative_cells != 0:
        failures.append("negative_cells_after_final_clip")
    if not all_finite:
        failures.append("non_finite_cells")
    if overlap_gate > overlap_tol:
        failures.append("overlap_tolerance_exceeded")
    if total_rel > total_rel_tol:
        failures.append("total_tolerance_exceeded")

    return {
        "min_after": min_value,
        "negative_cells_after": negative_cells,
        "overlap_l1_after": overlap_l1,
        "overlap_gate_scale": gate_scale,
        "overlap_gate_after": overlap_gate,
        "total_error_after": total_abs,
        "total_error_rel": total_rel,
        "release_accepted": not failures,
        "release_failure_reasons": ";".join(failures),
        "release_overlap_tol": overlap_tol,
        "release_total_rel_tol": total_rel_tol,
    }


def reconstruct_from_eta(solver, q, eta, T):
    """Affine reconstruction P_A(q + [eta]_+) using matrix-free operators."""
    eta_hat = {C: np.maximum(eta[C], 0.0) for C in eta}
    ad = solver.adjoint(eta_hat)
    aq = solver.adjoint(q)
    x = {}
    for S in solver.blocks:
        if S == frozenset():
            x[S] = np.array([T])
        else:
            x[S] = (ad[S] + aq[S]) / solver.w[S]
    z = solver.forward(x)
    eta_min = min(float(np.min(a)) for a in eta.values())
    return z, eta_hat, eta_min


def release_mix(z, workload, T):
    """Mix an affine-consistent candidate with the uniform feasible point."""
    if T == 0.0:
        zero = {C: np.zeros_like(z[C]) for C in workload}
        return zero, 0.0, 0.0, 0.0

    rho = negative_rho(z, workload, T)
    uniform = {
        C: np.full_like(z[C], T / z[C].size, dtype=float)
        for C in workload
    }
    lam = rho / (1.0 + rho)
    mixed = {
        C: (z[C] + rho * uniform[C]) / (1.0 + rho)
        for C in workload
    }
    uniform_distance = flatten_diff_norm(z, uniform)
    return mixed, rho, lam, uniform_distance


NUMERIC_CLIP_TOL = 1e-8


def clip_and_reconcile(tables, solver, T):
    """Remove roundoff-scale negatives and restore affine table totals.

    The radial mixture is feasible in exact arithmetic.  This routine is only
    a finite-precision release serialization step.  Clipping changes each
    table total by the clipped negative mass, so positive cells are rescaled
    to the common total and the affine overlap projection is reapplied.  A
    final clip is accepted only when every remaining negative value is at
    most NUMERIC_CLIP_TOL.  Larger violations are returned unchanged and
    marked as not clip-repairable.
    """
    if T == 0.0:
        zero = {C: np.zeros_like(a) for C, a in tables.items()}
        return zero, 0.0, 0.0, "zero_total"

    negative_mass = float(sum(
        float(np.sum(np.maximum(-a, 0.0))) for a in tables.values()
    ))
    raw_min = min_cell(tables)
    if raw_min < -NUMERIC_CLIP_TOL:
        return tables, negative_mass, 0.0, "violation_above_clip_tolerance"

    clipped = {}
    for C, a in tables.items():
        nonnegative = np.maximum(a, 0.0)
        total = float(nonnegative.sum())
        if total > 0.0:
            clipped[C] = nonnegative * (T / total)
        else:
            clipped[C] = np.full_like(nonnegative, T / nonnegative.size)

    projected = affine_project(solver, clipped, T)
    projected_min = min_cell(projected)
    if projected_min < -NUMERIC_CLIP_TOL:
        correction = flatten_diff_norm(projected, tables)
        return (
            projected, negative_mass, correction,
            "affine_reprojection_negative",
        )

    final = {C: np.maximum(a, 0.0) for C, a in projected.items()}
    correction = flatten_diff_norm(final, tables)
    return final, negative_mass, correction, "numeric_clip_reconciled"


def conditional_metrics(q, T, z_solver, z_release, true, solver, n):
    from crosstable_query_eval import conditional_tv_joint

    simplex = apply_per_table(q, lambda a: simplex_project(a, T))
    methods = {
        "ivw": q,
        "simplex": simplex,
        "ftjmp": z_solver,
        "release": z_release,
    }
    cond = conditional_tv_joint(
        methods,
        true,
        solver,
        "income>50K",
        n,
    )
    return {
        "cond_tv_solver": cond["cond_tv_ftjmp"],
        "cond_tv_release": cond["cond_tv_release"],
        "cond_invalid_solver": cond["invalid_ftjmp"],
        "cond_invalid_release": cond["invalid_release"],
        "cond_common_coverage": cond["cond_common_coverage"],
    }


def evaluate_run(dataset, epsilon, seed, q, T, true, n, cols, domain,
                 workload, K=""):
    solver = FTJMP(cols, domain, workload)

    t0 = time.perf_counter()
    z_returned, iterations, eta = solver.solve(
        q, T, rel=1e-7, return_eta=True
    )
    solve_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    z, eta_hat, eta_min = reconstruct_from_eta(solver, q, eta, T)
    reconstruct_s = time.perf_counter() - t0
    delta_rec = flatten_diff_norm(z_returned, z)

    t0 = time.perf_counter()
    z_mixed, rho, lam, uniform_distance = release_mix(z, workload, T)
    (
        z_release,
        clip_negative_mass,
        clip_correction,
        clip_status,
    ) = clip_and_reconcile(z_mixed, solver, T)
    repair_s = time.perf_counter() - t0

    utility_before = utility(z, true, n)
    utility_release = utility(z_release, true, n)
    displacement = flatten_diff_norm(z_release, z)
    norm_z = flatten_norm(z)
    release_gate = validate_release(z_release, cols, T)
    overlap_n_after = overlap_max(z_release, cols, n)

    row = {
        "dataset": dataset,
        "epsilon": epsilon,
        "seed": seed,
        "K": K,
        "n": n,
        "T": T,
        "n_tables": len(workload),
        "total_cells": int(sum(a.size for a in z.values())),
        "iterations": int(iterations),
        "solve_s": solve_s,
        "reconstruct_s": reconstruct_s,
        "repair_s": repair_s,
        "delta_rec": delta_rec,
        "eta_min": eta_min,
        "rho_eta": rho,
        "lambda_mix": lam,
        "clip_tol": NUMERIC_CLIP_TOL,
        "clip_negative_mass": clip_negative_mass,
        "clip_correction_l2": clip_correction,
        "clip_status": clip_status,
        "min_before": min_cell(z),
        "min_after": min_cell(z_release),
        "negative_cells_before": negative_count(z),
        "negative_cells_after": negative_count(z_release),
        "overlap_before": overlap_max(z, cols, n),
        "overlap_after": overlap_n_after,
        "overlap_l1_over_n_after": overlap_n_after,
        "total_error_before": total_error_max(z, T),
        "total_error_after": total_error_max(z_release, T),
        "mean_l1_before": utility_before["mean_l1"],
        "mean_l1_release": utility_release["mean_l1"],
        "mean_l1_delta": (
            utility_release["mean_l1"] - utility_before["mean_l1"]
        ),
        "mean_l2_before": utility_before["mean_l2"],
        "mean_l2_release": utility_release["mean_l2"],
        "displacement_l2": displacement,
        "displacement_over_n": displacement / n,
        "relative_displacement": displacement / max(1.0, norm_z),
        "uniform_distance_over_n": uniform_distance / n if T > 0 else 0.0,
        "cond_tv_solver": "",
        "cond_tv_release": "",
        "cond_invalid_solver": "",
        "cond_invalid_release": "",
        "cond_common_coverage": "",
    }
    row.update(release_gate)

    if dataset == "adult":
        row.update(conditional_metrics(
            q, T, z, z_release, true, solver, n
        ))

    return row


def adult_run(epsilon, seed):
    from historical_confirm import build_dataset, generic_transcript

    X, domain, cols, workload = build_dataset("adult")
    n = X.shape[0]
    q, T, true = generic_transcript(
        X, domain, cols, workload, epsilon, seed
    )
    return evaluate_run(
        "adult", epsilon, seed, q, T, true, n, cols, domain, workload
    )


def loans_run(epsilon, seed, K):
    cache = (
        HERE / "results"
        / f"loans_transcript_K{K}_eps{epsilon}_seed{seed}.pkl"
    )
    if cache.exists():
        with cache.open("rb") as f:
            cached = pickle.load(f)
        q = {frozenset(C): v for C, v in cached["q"].items()}
        T = cached["T"]
        cols = cached["cols"]
        domain = cached["domain"]
        workload = [frozenset(C) for C in cached["workload"]]

        import pandas as pd
        from tens_daderp.tens_query import ShapeManager
        from tens_daderp.measurement import get_marg
        from loans_transcript import LOANS_DATA

        df = pd.read_csv(LOANS_DATA / "loans_orig.csv")
        domain_for_shape = {c: domain[c] for c in cols}
        shape_manager = ShapeManager(domain_for_shape, cols)
        X = df.values
        rng = np.random.default_rng(seed)
        true = {
            C: get_marg(X, shape_manager, C, rng) for C in workload
        }
        n = X.shape[0]
    else:
        from loans_transcript import run_loans_transcript

        tr = run_loans_transcript(epsilon, seed, K=K)
        q, T = tr["ivw"], tr["T"]
        cols, domain, workload = tr["cols"], tr["domain"], tr["workload"]
        true, n = tr["true"], tr["n"]

    return evaluate_run(
        "loans", epsilon, seed, q, T, true, n, cols, domain, workload, K=K
    )


def existing_keys(path):
    keys = set()
    if not path.exists():
        return keys
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            keys.add((
                row["dataset"], row["epsilon"], row["seed"], str(row["K"])
            ))
    return keys


def append_rows(path, rows):
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
        f.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["adult", "loans"], required=True)
    parser.add_argument("--eps", default="0.1,1.0")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--loans-K", default="64,128,256,512")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    eps_list = [float(x) for x in args.eps.split(",") if x]
    seeds = (
        [int(x) for x in args.seeds.split(",") if x]
        if args.seeds else list(range(1001, 1011))
    )

    default_name = (
        "release_repair_adult.csv" if args.dataset == "adult"
        else "release_repair_loans.csv"
    )
    out = Path(args.output) if args.output else HERE / "results" / default_name
    done = existing_keys(out)

    if args.dataset == "adult":
        jobs = [
            (eps, seed, "")
            for eps in eps_list
            for seed in seeds
        ]
    else:
        ks = [int(x) for x in args.loans_K.split(",") if x]
        jobs = [
            (eps, seed, K)
            for K in ks
            for eps in eps_list
            for seed in seeds
        ]

    for eps, seed, K in jobs:
        key = (args.dataset, str(eps), str(seed), str(K))
        if key in done:
            print(f"skip {key}", flush=True)
            continue

        if args.dataset == "adult":
            row = adult_run(eps, seed)
        else:
            row = loans_run(eps, seed, K)

        append_rows(out, [row])
        done.add(key)
        print(
            f"{args.dataset} K={K} eps={eps} seed={seed} "
            f"rho={row['rho_eta']:.3e} "
            f"min {row['min_before']:.3e} -> {row['min_after']:.3e} "
            f"ov {row['overlap_before']:.2e} -> {row['overlap_after']:.2e} "
            f"relD={row['relative_displacement']:.3e} "
            f"dL1={row['mean_l1_delta']:.3e} "
            f"repair={row['repair_s']:.4f}s",
            flush=True,
        )

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
