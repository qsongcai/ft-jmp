"""Compare posterior distance bounds on the six small FT-JMP QP scenarios.

This script reuses the deterministic dual trajectory and Clarabel/SCS reference
from step3_cert_experiments.py. It adds two bounds evaluated from the same
checkpoint quantities:

1. C_seg, a quadratic bound from the feasible segment repair
   y = (z_eta + rho z0) / (1 + rho).
2. G_repair, the triangle extension of the feasible-point primal-dual gap bound
   for y from Supplementary Appendix A.2.

C_best is the pointwise minimum of the current T3+ certificate, C_seg, and
G_repair. The calculations are floating-point diagnostics, not directed-rounding
certificates.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from qp_reference import scenarios  # noqa: E402
from step3_cert_experiments import (  # noqa: E402
    T_QP,
    apg,
    build_scenario,
    perturb_q,
    reference_qp,
    uniform_point,
)

RECORD_ITERS = {1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1500, 3000}
MAX_ITER = 3000
NUMERIC_TOL = 1e-9
CLIP_TOL = 1e-8


def run_variant(variant, scenario_name, solver, q, model, z_ref, eps_qp):
    qf = model.flatten(q)
    z0 = model.flatten(uniform_point(solver, T_QP))
    _, _, trace, _, _ = apg(
        solver,
        q,
        T_QP,
        model,
        test_fn=None,
        record_iters=RECORD_ITERS,
        max_iter=MAX_ITER,
    )

    rows = []
    for iteration, info in trace:
        zf = info["zf"]
        rho = float(info["rho"])
        h_sq = float(info["negative_distance_sq"])
        h = float(np.sqrt(max(h_sq, 0.0)))

        eta_z = float(info["eta_z"])
        rho_eta_z0 = float(info["rho_eta_zcirc"])
        eta_z0 = rho_eta_z0 / rho if rho > 1e-300 else 0.0

        mix = 1.0 + rho
        a_repair = rho / mix * h
        b_raw = (eta_z + rho_eta_z0) / mix

        # In exact arithmetic eta >= 0 and y >= 0, so b >= 0. A tiny negative
        # computed value is cancellation/roundoff in this diagnostic.
        if -CLIP_TOL <= b_raw < 0.0:
            b_reported, b_clipped = 0.0, True
        else:
            b_reported = max(b_raw, 0.0)
            b_clipped = b_raw < 0.0

        c_seg = 0.5 * (
            a_repair
            + np.sqrt(max(a_repair * a_repair + 4.0 * b_reported, 0.0))
        )

        y = (zf + rho * z0) / mix
        f_x = 0.5 * float(np.sum((zf - qf) ** 2))
        f_y = 0.5 * float(np.sum((y - qf) ** 2))
        dual_eta = f_x - eta_z
        gap_direct = f_y - dual_eta

        # Exact projection algebra gives f(y)-D(eta)=b+a^2/2.  Evaluate it
        # directly to avoid cancellation between f(y), f(x), and eta^T x.
        gap_identity = b_reported + 0.5 * a_repair * a_repair
        gap_raw = gap_identity

        if -CLIP_TOL <= gap_direct < 0.0:
            gap_direct_clipped = True
        else:
            gap_direct_clipped = gap_direct < 0.0

        if -CLIP_TOL <= gap_raw < 0.0:
            gap_reported, gap_clipped = 0.0, True
        else:
            gap_reported = max(gap_raw, 0.0)
            gap_clipped = gap_raw < 0.0

        g_feasible_y = float(np.sqrt(2.0 * gap_reported))
        g_repair = a_repair + g_feasible_y

        c_old = float(info["C_old"])
        c_current = float(info["C"])
        c_best = min(c_current, float(c_seg), g_repair)
        actual_error = float(np.linalg.norm(zf - z_ref))

        def valid(bound):
            return actual_error <= bound + NUMERIC_TOL

        def valid_with_qp_spread(bound):
            return actual_error <= bound + float(eps_qp) + NUMERIC_TOL

        row = {
            "scenario": scenario_name,
            "variant": variant,
            "iter": int(iteration),
            "actual_error": actual_error,
            "eps_qp": float(eps_qp),
            "rho": rho,
            "feasible_flag": bool(info["feasible"]),
            "h": h,
            "a_repair": float(a_repair),
            "eta_z": eta_z,
            "eta_z0": float(eta_z0),
            "rho_eta_z0": rho_eta_z0,
            "b_raw": float(b_raw),
            "b_reported": float(b_reported),
            "b_clipped": bool(b_clipped),
            "f_y": float(f_y),
            "dual_objective": float(dual_eta),
            "gap_direct": float(gap_direct),
            "gap_direct_negative_clipped": bool(gap_direct_clipped),
            "gap_identity": float(gap_identity),
            "gap_raw": float(gap_raw),
            "gap_reported": float(gap_reported),
            "gap_clipped": bool(gap_clipped),
            "c_old": c_old,
            "c_current": c_current,
            "c_seg": float(c_seg),
            "g_feasible_y": g_feasible_y,
            "g_repair": float(g_repair),
            "c_best": float(c_best),
            "seg_over_current": (
                float(c_seg / c_current) if c_current > 1e-300 else None
            ),
            "gap_over_current": (
                float(g_repair / c_current) if c_current > 1e-300 else None
            ),
            "best_over_current": (
                float(c_best / c_current) if c_current > 1e-300 else None
            ),
            "current_valid": valid(c_current),
            "seg_valid": valid(float(c_seg)),
            "gap_valid": valid(g_repair),
            "best_valid": valid(c_best),
            "current_valid_with_qp_spread": valid_with_qp_spread(c_current),
            "seg_valid_with_qp_spread": valid_with_qp_spread(float(c_seg)),
            "gap_valid_with_qp_spread": valid_with_qp_spread(g_repair),
            "best_valid_with_qp_spread": valid_with_qp_spread(c_best),
        }
        rows.append(row)
    return rows


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    rng = np.random.default_rng(77)
    all_rows = []
    summaries = {}

    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)
        z_ref, _, eps_qp = reference_qp(model, qv)
        rows = run_variant(
            "canonical", name, solver, q, model, z_ref, eps_qp
        )
        all_rows.extend(rows)

        q_inf = perturb_q(q, solver.workload, T_QP)
        qv_inf = model.flatten(q_inf)
        z_ref_inf, _, eps_inf = reference_qp(model, qv_inf)
        inf_solver = FTJMP(model.cols, model.domain, solver.workload)
        inf_rows = run_variant(
            "infeasible_perturbation",
            name,
            inf_solver,
            q_inf,
            model,
            z_ref_inf,
            eps_inf,
        )
        all_rows.extend(inf_rows)

        combined = rows + inf_rows
        active = [r for r in combined if r["rho"] > 1e-12]
        seg_tighter = [
            r for r in active
            if r["seg_over_current"] is not None
            and r["seg_over_current"] < 0.999
        ]
        best_tighter = [
            r for r in combined
            if r["best_over_current"] is not None
            and r["best_over_current"] < 0.999
        ]

        def invalid_count(bound, qp_spread=False):
            key = (
                f"{bound}_valid_with_qp_spread"
                if qp_spread
                else f"{bound}_valid"
            )
            return sum(not r[key] for r in combined)

        summaries[name] = {
            "eps_qp_canonical": float(eps_qp),
            "eps_qp_infeasible": float(eps_inf),
            "n_checkpoints": len(combined),
            "n_positive_rho": len(active),
            "n_seg_tighter_than_current": len(seg_tighter),
            "n_best_tighter_than_current": len(best_tighter),
            "current_invalid_exact_tol": invalid_count("current"),
            "seg_invalid_exact_tol": invalid_count("seg"),
            "gap_invalid_exact_tol": invalid_count("gap"),
            "best_invalid_exact_tol": invalid_count("best"),
            "current_invalid_qp_spread": invalid_count("current", True),
            "seg_invalid_qp_spread": invalid_count("seg", True),
            "gap_invalid_qp_spread": invalid_count("gap", True),
            "best_invalid_qp_spread": invalid_count("best", True),
        }
        print(
            f"{name}: checkpoints={len(combined)}, "
            f"positive_rho={len(active)}, seg_tighter={len(seg_tighter)}, "
            f"best_tighter={len(best_tighter)}",
            flush=True,
        )

    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    json_path = results_dir / "segment_cert_comparison.json"
    csv_path = results_dir / "segment_cert_comparison.csv"

    payload = {
        "T": T_QP,
        "seed": 77,
        "max_iter": MAX_ITER,
        "record_iters": sorted(RECORD_ITERS),
        "numeric_tol": NUMERIC_TOL,
        "clip_tol": CLIP_TOL,
        "note": (
            "Double-precision diagnostic comparison. The bounds are exact-arithmetic "
            "constructions; reported values and Clarabel/SCS references are approximate."
        ),
        "summary": summaries,
        "rows": all_rows,
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    positive = [r for r in all_rows if r["rho"] > 1e-12]
    print("-" * 70)
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    print(
        f"total={len(all_rows)}, positive_rho={len(positive)}, "
        f"seg_tighter="
        f"{sum((r['seg_over_current'] or 1.0) < 0.999 for r in positive)}, "
        f"best_tighter="
        f"{sum((r['best_over_current'] or 1.0) < 0.999 for r in all_rows)}"
    )
    for bound in ["current", "seg", "gap", "best"]:
        bad_exact = sum(not r[f"{bound}_valid"] for r in all_rows)
        bad_qp = sum(
            not r[f"{bound}_valid_with_qp_spread"] for r in all_rows
        )
        print(
            f"{bound}: invalid_exact_tol={bad_exact}, "
            f"invalid_qp_spread={bad_qp}"
        )


if __name__ == "__main__":
    main()
