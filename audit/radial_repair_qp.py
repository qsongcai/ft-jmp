"""Consistency-preserving uniform-mixing radial repair on six QP scenarios.

For an input transcript q, the baseline first applies the matrix-free affine
projection z0 = P_A(q), then mixes z0 with the strictly feasible uniform point:

    rho = max_C (N_C / T) ||[z0_C]_-||_inf,
    z_rad = (z0 + rho z_uniform) / (1 + rho).

Unlike per-table simplex projection, this construction preserves the common
total and all affine overlap constraints. The script compares IVW, simplex,
radial repair, the production FT-JMP iterate, and the Clarabel QP reference.

All checks are double-precision diagnostics against approximate QP solutions.
They are not directed-rounding certificates.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import (  # noqa: E402
    apply_per_table,
    overlap_discrepancies,
    simplex_project,
)
from qp_reference import scenarios  # noqa: E402
from step3_cert_experiments import (  # noqa: E402
    T_QP,
    build_scenario,
    perturb_q,
    reference_qp,
    uniform_point,
)

NUMERIC_TOL = 1e-8
DEN_REL_TOL = 1e-12


def affine_project(solver, q, total):
    """Return P_A(q) using the zero-dual Helmert reconstruction."""
    aq = solver.adjoint(q)
    x = {}
    for block in solver.blocks:
        if block == frozenset():
            x[block] = np.array([total])
        else:
            x[block] = aq[block] / solver.w[block]
    return solver.forward(x)


def negative_rho(tables, workload, total):
    rho = 0.0
    for clique in workload:
        n_cells = tables[clique].size
        worst_negative = float(np.maximum(-tables[clique], 0.0).max())
        rho = max(rho, worst_negative * n_cells / total)
    return float(rho)


def flatten_tables(model, tables):
    return model.flatten(tables)


def overlap_max(tables, solver):
    values = overlap_discrepancies(tables, solver.cols, T_QP)
    return float(np.max(values)) if len(values) else 0.0


def feasibility(model, zf):
    residual = model.primal_residuals(zf)
    return {
        "max_equality_residual": float(residual["max_equality_residual"]),
        "max_overlap_residual": float(residual["max_overlap_error"]),
        "max_total_error": float(residual["max_total_error"]),
        "min_cell": float(zf.min()),
        "max_negative_violation": float(residual["max_nonneg_violation"]),
    }


def method_row(scenario, variant, method, qv, zf, model, solver, runtime,
               iterations=None):
    objective_sq = float(np.sum((zf - qv) ** 2))
    row = {
        "scenario": scenario,
        "variant": variant,
        "method": method,
        "runtime_s": float(runtime),
        "iterations": iterations,
        "objective_sq": objective_sq,
        "half_objective": 0.5 * objective_sq,
        "distance_to_qp": None,
        "overlap_l1_norm": overlap_max(model.unflatten(zf), solver),
        "rho_after_affine": None,
        "affine_to_mix_distance": None,
        "reference_spread": None,
        "note": "",
        **feasibility(model, zf),
    }
    return row


def evaluate_variant(scenario, variant, solver, q, model, z_qp, eps_qp):
    qv = flatten_tables(model, q)
    uv = flatten_tables(model, uniform_point(solver, T_QP))
    rows = []

    # IVW / affine input as released.
    t0 = time.perf_counter()
    q_feas = affine_project(solver, q, T_QP)
    q_feas_time = time.perf_counter() - t0
    qf = flatten_tables(model, q_feas)
    ivw_row = method_row(
        scenario, variant, "IVW_affine", qv, qf, model, solver, q_feas_time
    )
    ivw_row["distance_to_qp"] = float(np.linalg.norm(qf - z_qp))
    ivw_row["note"] = "Affine projection of released IVW; not nonnegative repair."
    rows.append(ivw_row)

    # Per-table simplex baseline. It enforces totals and nonnegativity but not
    # cross-table overlap consistency.
    t0 = time.perf_counter()
    simp_tables = apply_per_table(
        q, lambda a: simplex_project(a, T_QP)
    )
    simp_time = time.perf_counter() - t0
    simpf = flatten_tables(model, simp_tables)
    simp_row = method_row(
        scenario, variant, "simplex", qv, simpf, model, solver, simp_time
    )
    simp_row["distance_to_qp"] = float(np.linalg.norm(simpf - z_qp))
    rows.append(simp_row)

    # Uniform-mixing radial repair after the same affine projection used by the
    # matrix-free solver.
    t0 = time.perf_counter()
    z0_tables = affine_project(solver, q, T_QP)
    rho0 = negative_rho(z0_tables, solver.workload, T_QP)
    z0 = flatten_tables(model, z0_tables)
    z_rad = (z0 + rho0 * uv) / (1.0 + rho0)
    radial_time = time.perf_counter() - t0
    rad_row = method_row(
        scenario, variant, "radial_uniform_mix", qv, z_rad, model, solver,
        radial_time,
    )
    rad_row["distance_to_qp"] = float(np.linalg.norm(z_rad - z_qp))
    rad_row["rho_after_affine"] = rho0
    rad_row["affine_to_mix_distance"] = float(
        rho0 / (1.0 + rho0) * np.linalg.norm(z0 - uv)
    )
    rows.append(rad_row)

    # Production FT-JMP stopping path. The QP vector remains the reference used
    # for the geometric decomposition.
    fresh = FTJMP(model.cols, model.domain, solver.workload)
    t0 = time.perf_counter()
    ft_tables, iterations = fresh.solve(q, T_QP)
    ft_time = time.perf_counter() - t0
    ftf = flatten_tables(model, ft_tables)
    ft_row = method_row(
        scenario, variant, "FTJMP", qv, ftf, model, solver, ft_time,
        iterations=int(iterations),
    )
    ft_row["distance_to_qp"] = float(np.linalg.norm(ftf - z_qp))
    rows.append(ft_row)

    qp_row = method_row(
        scenario, variant, "Clarabel_QP", qv, z_qp, model, solver, 0.0
    )
    qp_row["distance_to_qp"] = 0.0
    qp_row["reference_spread"] = float(eps_qp)
    rows.append(qp_row)

    d_rad = float(np.sum((z_rad - qv) ** 2))
    d_star = float(np.sum((z_qp - qv) ** 2))
    e_rad = float(np.sum((z_rad - z_qp) ** 2))
    cross = float(2.0 * (z_qp - qv) @ (z_rad - z_qp))
    identity_residual = d_rad - d_star - e_rad - cross
    projection_violation = float((qv - z_qp) @ (z_rad - z_qp))
    denominator_scale = max(1.0, float(qv @ qv))
    denominator_near_zero = d_star <= DEN_REL_TOL * denominator_scale

    decomposition = {
        "scenario": scenario,
        "variant": variant,
        "rho_after_affine": rho0,
        "D_rad_sq": d_rad,
        "D_star_sq": d_star,
        "E_rad_to_star_sq": e_rad,
        "projection_cross_term": cross,
        "identity_residual": float(identity_residual),
        "projection_violation": projection_violation,
        "radial_minus_star_objective_sq": float(d_rad - d_star),
        "radial_to_star_distance": float(np.sqrt(max(e_rad, 0.0))),
        "radial_objective_ratio": (
            None if denominator_near_zero else float(d_rad / d_star)
        ),
        "denominator_near_zero": bool(denominator_near_zero),
        "eps_qp": float(eps_qp),
        "radial_feasible_within_tol": bool(
            rad_row["max_equality_residual"] <= NUMERIC_TOL
            and rad_row["max_negative_violation"] <= NUMERIC_TOL
            and rad_row["max_total_error"] <= NUMERIC_TOL
        ),
        "inequality_violation": float(
            d_star + e_rad - d_rad
        ),
        "inequality_holds_with_qp_tol": bool(
            d_rad + NUMERIC_TOL + 10.0 * eps_qp >= d_star + e_rad
        ),
        "projection_violation_holds": bool(
            projection_violation <= NUMERIC_TOL + 10.0 * eps_qp
        ),
    }
    return rows, decomposition


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    rng = np.random.default_rng(77)
    all_rows = []
    decompositions = []

    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)
        z_qp, _, eps_qp = reference_qp(model, qv)
        rows, decomp = evaluate_variant(
            name, "canonical", solver, q, model, z_qp, eps_qp
        )
        all_rows.extend(rows)
        decompositions.append(decomp)

        q_inf = perturb_q(q, solver.workload, T_QP)
        qv_inf = model.flatten(q_inf)
        z_qp_inf, _, eps_inf = reference_qp(model, qv_inf)
        inf_solver = FTJMP(model.cols, model.domain, solver.workload)
        inf_rows, inf_decomp = evaluate_variant(
            name,
            "infeasible_perturbation",
            inf_solver,
            q_inf,
            model,
            z_qp_inf,
            eps_inf,
        )
        all_rows.extend(inf_rows)
        decompositions.append(inf_decomp)

        print(
            f"{name}: canonical rho={decomp['rho_after_affine']:.3e}, "
            f"radial/D*={decomp['radial_objective_ratio']}, "
            f"ineq={decomp['inequality_holds_with_qp_tol']}; "
            f"perturbed rho={inf_decomp['rho_after_affine']:.3e}, "
            f"radial/D*={inf_decomp['radial_objective_ratio']}, "
            f"ineq={inf_decomp['inequality_holds_with_qp_tol']}",
            flush=True,
        )

    active = [
        d for d in decompositions
        if not d["denominator_near_zero"] and d["rho_after_affine"] > 1e-10
    ]
    ratios = [d["radial_objective_ratio"] for d in active]
    summary = {
        "n_variants": len(decompositions),
        "n_active_negative": sum(d["rho_after_affine"] > 1e-10
                                 for d in decompositions),
        "n_ratio_reported": len(ratios),
        "median_radial_to_qp_objective_ratio": (
            float(np.median(ratios)) if ratios else None
        ),
        "min_radial_to_qp_objective_ratio": min(ratios) if ratios else None,
        "max_radial_to_qp_objective_ratio": max(ratios) if ratios else None,
        "n_radial_feasible": sum(d["radial_feasible_within_tol"]
                                for d in decompositions),
        "n_inequality_hold": sum(d["inequality_holds_with_qp_tol"]
                                 for d in decompositions),
        "n_projection_violation_hold": sum(
            d["projection_violation_holds"] for d in decompositions
        ),
        "max_abs_identity_residual": float(
            max(abs(d["identity_residual"]) for d in decompositions)
        ),
        "max_equality_residual": float(max(
            r["max_equality_residual"] for r in all_rows
            if r["method"] == "radial_uniform_mix"
        )),
        "max_negative_violation": float(max(
            r["max_negative_violation"] for r in all_rows
            if r["method"] == "radial_uniform_mix"
        )),
        "max_overlap_residual": float(max(
            r["max_overlap_residual"] for r in all_rows
            if r["method"] == "radial_uniform_mix"
        )),
    }

    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    json_path = results_dir / "radial_repair_qp.json"
    csv_path = results_dir / "radial_repair_qp.csv"

    payload = {
        "T": T_QP,
        "seed": 77,
        "numeric_tol": NUMERIC_TOL,
        "denominator_relative_tol": DEN_REL_TOL,
        "summary": summary,
        "decompositions": decompositions,
        "rows": all_rows,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    fieldnames = list(all_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("-" * 72)
    print(json.dumps(summary, indent=2))
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
