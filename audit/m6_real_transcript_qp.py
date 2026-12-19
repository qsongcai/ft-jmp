"""M6: FT-JMP and compressed explicit QPs on the same real Loans transcript.

Unlike compressed_constraint_model.py, which uses a random consistent q with
fixed total 100, this driver uses one AIM+GReM/IVW Loans transcript for each
(K, epsilon, seed). FT-JMP, the star-equality QP, and the auxiliary-marginal
QP receive exactly the same noisy vector q and published total T.

Loans has a large count scale, so absolute cell differences are accompanied
by normalized differences. Solver status and achieved residuals are retained.
A failed tightening attempt is not hidden: the primary successful solution can
still be selected while the tighter failure remains in the attempt log.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
CHAT_ROOT = HERE.parents[1]

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("AIM_DADERP_PATH", str(CHAT_ROOT / "tens_daderp"))
os.environ.setdefault("FTJMP_LOANS_DATA_DIR", str(CHAT_ROOT / "exp_ftjmp"))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from cert_matrixfree import certify  # noqa: E402
from compressed_constraint_model import build_auxiliary, build_star  # noqa: E402
from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import overlap_discrepancies  # noqa: E402
from loans_transcript import run_loans_transcript  # noqa: E402

RESULT_DIR = HERE / "results" / "m6_real_transcript_v1"
FIELDS = [
    "K", "epsilon", "seed", "method", "selected", "attempt_index",
    "n_attempts", "qp_solver", "qp_tolerance", "status", "passed_equivalence",
    "selection_reason", "build_s", "solve_s", "wall_s", "method_wall_s",
    "iterations", "objective", "equality_residual", "nonneg_violation",
    "normalized_equality", "normalized_nonneg", "overlap_l1_over_n",
    "max_abs_z_diff_vs_ft", "normalized_z_diff_vs_ft",
    "objective_diff_vs_ft", "objective_relative_diff_vs_ft",
    "ft_max_normalized_kkt", "ft_iterations", "ft_solve_s",
    "rows", "columns", "nnz", "peak_rss_mib", "error",
]


def flatten_tables(tables, workload):
    return np.concatenate([
        np.asarray(tables[C], dtype=np.float64).reshape(-1)
        for C in workload
    ])


def overlap_l1_max(tables, cols, n):
    values = overlap_discrepancies(tables, cols, n)
    return float(np.max(values)) if len(values) else 0.0


def peak_rss_mib():
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def solve_ft(cols, domain, workload, q, T, rel):
    build_start = time.perf_counter()
    solver = FTJMP(cols, domain, workload)
    build_s = time.perf_counter() - build_start

    solve_start = time.perf_counter()
    z, iterations, eta = solver.solve(q, T, rel=rel, return_eta=True)
    solve_s = time.perf_counter() - solve_start

    certify_start = time.perf_counter()
    kkt = certify(solver, z, q, eta, T, threshold=max(rel * 10.0, 1e-7))
    certify_s = time.perf_counter() - certify_start
    z_vec = flatten_tables(z, workload)
    return {
        "z": z,
        "z_vec": z_vec,
        "build_s": build_s,
        "solve_s": solve_s,
        "certify_s": certify_s,
        "wall_s": solve_s + certify_s,
        "iterations": int(iterations),
        "status": (
            "optimal"
            if kkt["max_normalized_residual"] <= max(rel * 10.0, 1e-7)
            else "kkt_threshold_not_met"
        ),
        "equality_residual": max(
            kkt["max_total_error"], kkt["max_overlap_error"]
        ),
        "nonneg_violation": kkt["max_nonneg_violation"],
        "kkt": kkt,
        "ft_iterations": int(iterations),
        "ft_solve_s": solve_s,
        "solver": solver,
    }


def solve_explicit(builder, cols, domain, workload, q_target, count_scale,
                   tolerance, time_limit_s, solver_name="CLARABEL"):
    import cvxpy as cp

    # Solve the dimensionless p=z/T problem. Loans T is tens of thousands, and
    # forming the QP directly in counts worsens Clarabel scaling/failures.
    build_start = time.perf_counter()
    layout = builder(cols, domain, workload, 1.0)
    build_s = time.perf_counter() - build_start

    x = cp.Variable(layout.columns)
    p = x[:q_target.size]
    constraints = [layout.A @ x == layout.b, p >= 0]
    objective = cp.Minimize(0.5 * cp.sum_squares(p - q_target))
    problem = cp.Problem(objective, constraints)

    if solver_name == "SCS":
        solve_kwargs = {
            "solver": cp.SCS,
            "eps": tolerance,
            "max_iters": 200000,
            "verbose": False,
        }
    else:
        solver_name = "CLARABEL"
        solve_kwargs = {
            "solver": cp.CLARABEL,
            "tol_gap_abs": tolerance,
            "tol_gap_rel": tolerance,
            "tol_feas": tolerance,
            "max_iter": 200000,
            "verbose": False,
        }
        if time_limit_s is not None:
            solve_kwargs["time_limit"] = float(time_limit_s)

    solve_start = time.perf_counter()
    error = ""
    try:
        problem.solve(**solve_kwargs)
    except TypeError:
        try:
            if solver_name == "CLARABEL":
                solve_kwargs.pop("time_limit", None)
            problem.solve(**solve_kwargs)
        except Exception as exc:  # noqa: BLE001 - recorded as solver failure
            error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - recorded as solver failure
        error = f"{type(exc).__name__}: {exc}"
    wall_s = time.perf_counter() - solve_start

    if x.value is None:
        return {
            "z_vec": None,
            "build_s": build_s,
            "solve_s": None,
            "wall_s": wall_s,
            "iterations": None,
            "solver": solver_name,
            "status": problem.status or "solve_failed",
            "objective": None,
            "equality_residual": None,
            "nonneg_violation": None,
            "rows": layout.rows,
            "columns": layout.columns,
            "nnz": layout.nnz,
            "error": error or "no solution returned",
            "layout": layout,
        }

    x_value = np.asarray(x.value, dtype=np.float64)
    p_vec = x_value[:q_target.size]
    equality_norm = layout.residual(x_value)
    nonneg_norm = float(max(0.0, -np.min(p_vec)))
    objective_scaled = 0.5 * float(np.sum((p_vec - q_target) ** 2))
    z_vec = count_scale * p_vec
    equality_residual = count_scale * equality_norm
    nonneg_violation = count_scale * nonneg_norm
    objective = (count_scale ** 2) * objective_scaled
    stats = problem.solver_stats
    return {
        "z_vec": z_vec,
        "build_s": build_s,
        "solve_s": (None if stats.solve_time is None
                    else float(stats.solve_time)),
        "wall_s": wall_s,
        "iterations": stats.num_iters,
        "solver": solver_name,
        "status": problem.status or "unknown",
        "objective": objective,
        "equality_residual": equality_residual,
        "nonneg_violation": nonneg_violation,
        "rows": layout.rows,
        "columns": layout.columns,
        "nnz": layout.nnz,
        "error": error,
        "layout": layout,
    }


def z_dict_from_vector(layout, z_vec):
    return {
        C: z_vec[layout.z_slice(C)].reshape(
            tuple(layout.domain[a] for a in layout.cols if a in C)
        )
        for C in layout.workload
    }


def normalized(value, scale):
    if value is None:
        return None
    return float(value / scale)


def attempt_metrics(solved, ft_vec, ft_objective, primal_scale):
    z_vec = solved.get("z_vec")
    if z_vec is None:
        return {
            "normalized_equality": None,
            "normalized_nonneg": None,
            "z_diff": None,
            "normalized_z_diff": None,
            "objective_diff": None,
            "objective_relative_diff": None,
        }
    z_diff = float(np.max(np.abs(z_vec - ft_vec)))
    objective_diff = (
        None if solved["objective"] is None
        else abs(solved["objective"] - ft_objective)
    )
    return {
        "normalized_equality": normalized(
            solved["equality_residual"], primal_scale
        ),
        "normalized_nonneg": normalized(
            solved["nonneg_violation"], primal_scale
        ),
        "z_diff": z_diff,
        "normalized_z_diff": z_diff / primal_scale,
        "objective_diff": objective_diff,
        "objective_relative_diff": (
            None if objective_diff is None
            else objective_diff / max(1.0, abs(ft_objective))
        ),
    }


def equivalence_passed(metrics, solved, feasible_target, z_target,
                       objective_target):
    if solved.get("status") != "optimal":
        return False
    required = [
        metrics["normalized_equality"],
        metrics["normalized_nonneg"],
        metrics["normalized_z_diff"],
        metrics["objective_relative_diff"],
    ]
    if any(v is None for v in required):
        return False
    return (
        metrics["normalized_equality"] <= feasible_target
        and metrics["normalized_nonneg"] <= feasible_target
        and metrics["normalized_z_diff"] <= z_target
        and metrics["objective_relative_diff"] <= objective_target
    )


def solve_qp_method(method, builder, cols, domain, workload, q_target,
                    count_scale, ft_vec, ft_objective, primal_scale,
                    tolerances, time_limit_s, feasible_target, z_target,
                    objective_target):
    attempts = []
    raw_attempts = []
    selected_index = None
    method_start = time.perf_counter()

    selection_reason = "no_attempt_selected"
    for index, tolerance in enumerate(tolerances):
        solved = solve_explicit(
            builder, cols, domain, workload, q_target, count_scale,
            tolerance, time_limit_s,
        )
        metrics = attempt_metrics(
            solved, ft_vec, ft_objective, primal_scale
        )
        passed = equivalence_passed(
            metrics, solved, feasible_target, z_target, objective_target
        )
        attempt = {
            "attempt_index": index,
            "qp_tolerance": tolerance,
            "passed_equivalence": passed,
            **{k: v for k, v in solved.items() if k not in {"z_vec", "layout"}},
            **metrics,
        }
        attempts.append(attempt)
        raw_attempts.append({**attempt, "z_vec": solved.get("z_vec"),
                             "layout": solved.get("layout")})

        if selected_index is None and solved.get("z_vec") is not None:
            selected_index = index
        if passed:
            selected_index = index
            selection_reason = "first_attempt_meeting_normalized_targets"
            break
        if solved.get("z_vec") is None and "SolverError" in solved.get("error", ""):
            break

    has_optimal_solution = any(
        a.get("z_diff") is not None and a.get("status") == "optimal"
        for a in attempts
    )
    if not has_optimal_solution:
        scs_index = len(attempts)
        scs_tolerance = min(1e-9, float(tolerances[0]))
        solved = solve_explicit(
            builder, cols, domain, workload, q_target, count_scale,
            scs_tolerance, time_limit_s, solver_name="SCS",
        )
        metrics = attempt_metrics(
            solved, ft_vec, ft_objective, primal_scale
        )
        passed = equivalence_passed(
            metrics, solved, feasible_target, z_target, objective_target
        )
        attempt = {
            "attempt_index": scs_index,
            "qp_tolerance": scs_tolerance,
            "passed_equivalence": passed,
            **{k: v for k, v in solved.items() if k not in {"z_vec", "layout"}},
            **metrics,
        }
        attempts.append(attempt)
        raw_attempts.append({**attempt, "z_vec": solved.get("z_vec"),
                             "layout": solved.get("layout")})
        if passed:
            selected_index = scs_index
            selection_reason = "scs_fallback_meeting_normalized_targets"

    if selected_index is None:
        selected_index = len(attempts) - 1
        selection_reason = "all_attempts_failed"
    elif not attempts[selected_index]["passed_equivalence"]:
        successful = [
            i for i, a in enumerate(attempts)
            if a.get("z_diff") is not None and a["status"] == "optimal"
        ]
        if successful:
            selected_index = min(
                successful,
                key=lambda i: (
                    attempts[i]["normalized_z_diff"]
                    if attempts[i]["normalized_z_diff"] is not None
                    else np.inf
                ),
            )
        selection_reason = "best_successful_attempt_by_normalized_z_diff"

    selected = attempts[selected_index]
    selected_raw = raw_attempts[selected_index]
    method_wall_s = time.perf_counter() - method_start
    return selected, selected_raw, attempts, selection_reason, method_wall_s


def run_size(K, epsilon, seed, ft_rel, tolerances, time_limit_s,
             feasible_target, z_target, objective_target,
             compute_overlap=True, only_method="all",
             transcript_cache=None, ft_reference_path=None):
    import pickle

    transcript_start = time.perf_counter()
    if transcript_cache is not None and Path(transcript_cache).exists():
        with Path(transcript_cache).open("rb") as handle:
            tr = pickle.load(handle)
        transcript_source = "pickle_cache"
    else:
        tr = run_loans_transcript(epsilon, seed, K=K)
        transcript_source = "fresh_aim_grem"
        if transcript_cache is not None:
            cache_path = Path(transcript_cache)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as handle:
                pickle.dump(tr, handle)
    transcript_s = time.perf_counter() - transcript_start
    cols, domain, workload = tr["cols"], tr["domain"], tr["workload"]
    q, T, n = tr["ivw"], tr["T"], tr["n"]
    q_vec = flatten_tables(q, workload)

    load_ft_reference = (
        only_method in {"star_qp", "auxiliary_qp"}
        and ft_reference_path is not None
        and Path(ft_reference_path).exists()
    )
    if load_ft_reference:
        reference = np.load(ft_reference_path, allow_pickle=True)
        ft_vec = np.asarray(reference["z_vec"], dtype=np.float64)
        ft_objective = float(reference["objective"])
        primal_scale = float(reference["primal_scale"])
        ft_overlap = (
            float(reference["overlap_l1_over_n"])
            if "overlap_l1_over_n" in reference.files
            else None
        )
        kkt_path = Path(str(ft_reference_path) + ".kkt.json")
        if kkt_path.exists():
            ft_kkt = json.loads(kkt_path.read_text())
        else:
            ft_kkt = {}
        ft_status_threshold = max(float(ft_rel) * 10.0, 1e-7)
        ft_status = (
            "optimal"
            if float(ft_kkt.get("max_normalized_residual", np.inf))
            <= ft_status_threshold
            else "kkt_threshold_not_met"
        )
        ft = {"z_vec": ft_vec, "solve_s": float(reference["ft_solve_s"]),
              "iterations": int(reference["ft_iterations"]),
              "equality_residual": float(reference["ft_equality_residual"]),
              "nonneg_violation": float(reference["ft_nonneg_violation"]),
              "build_s": float(reference["ft_build_s"]),
              "wall_s": float(reference["ft_wall_s"]),
              "status": ft_status}
    else:
        ft = solve_ft(cols, domain, workload, q, T, ft_rel)
        ft_vec = ft["z_vec"]
        ft_kkt = ft["kkt"]
        ft_overlap = overlap_l1_max(ft["z"], cols, n) if compute_overlap else None
        ft_objective = 0.5 * float(np.sum((ft_vec - q_vec) ** 2))
        primal_scale = 1.0 + float(np.max(np.abs(ft_vec)))
        if ft_reference_path is not None:
            reference_path = Path(ft_reference_path)
            reference_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                reference_path,
                z_vec=ft_vec,
                objective=ft_objective,
                primal_scale=primal_scale,
                overlap_l1_over_n=(ft_overlap if ft_overlap is not None else np.nan),
                ft_solve_s=ft["solve_s"],
                ft_iterations=ft["iterations"],
                ft_equality_residual=ft["equality_residual"],
                ft_nonneg_violation=ft["nonneg_violation"],
                ft_build_s=ft["build_s"],
                ft_wall_s=ft["wall_s"],
            )
            Path(str(reference_path) + ".kkt.json").write_text(
                json.dumps(ft_kkt, indent=2, default=str)
            )

    common = {
        "K": K,
        "epsilon": epsilon,
        "seed": seed,
        "ft_max_normalized_kkt": ft_kkt["max_normalized_residual"],
        "ft_iterations": ft["iterations"],
        "ft_solve_s": ft["solve_s"],
    }
    ft_row = {
        **common,
        "method": "FTJMP",
        "selected": True,
        "attempt_index": 0,
        "n_attempts": 1,
        "qp_solver": "matrix_free",
        "qp_tolerance": "",
        "status": ft["status"],
        "passed_equivalence": ft["status"] == "optimal",
        "selection_reason": "reference_solution",
        "build_s": ft["build_s"],
        "solve_s": ft["solve_s"],
        "wall_s": ft["wall_s"],
        "method_wall_s": ft["wall_s"],
        "peak_rss_mib": peak_rss_mib(),
        "iterations": ft["iterations"],
        "objective": ft_objective,
        "equality_residual": ft["equality_residual"],
        "nonneg_violation": ft["nonneg_violation"],
        "normalized_equality": ft["equality_residual"] / primal_scale,
        "normalized_nonneg": ft["nonneg_violation"] / primal_scale,
        "overlap_l1_over_n": ft_overlap,
        "max_abs_z_diff_vs_ft": 0.0,
        "normalized_z_diff_vs_ft": 0.0,
        "objective_diff_vs_ft": 0.0,
        "objective_relative_diff_vs_ft": 0.0,
        "rows": "",
        "columns": ft_vec.size,
        "nnz": "",
        "error": "",
    }

    result = {
        "K": K,
        "epsilon": epsilon,
        "seed": seed,
        "T": T,
        "n": n,
        "transcript_s": transcript_s,
        "transcript_source": transcript_source,
        "q_norm": float(np.linalg.norm(q_vec)),
        "primal_scale": primal_scale,
        "targets": {
            "feasible": feasible_target,
            "z_diff": z_target,
            "objective_relative": objective_target,
        },
        "ft": (
            {
                **{k: v for k, v in ft_row.items() if k not in common},
                "kkt": ft_kkt,
            }
            if only_method in {"all", "ftjmp", "FTJMP"}
            else {"reference_loaded": True, "kkt": ft_kkt}
        ),
        "methods": {},
    }
    include_ft_row = only_method in {"all", "ftjmp", "FTJMP"}
    rows = [ft_row] if include_ft_row else []

    method_builders = (
        ("star_qp", build_star),
        ("auxiliary_qp", build_auxiliary),
    )
    if only_method == "ftjmp":
        method_builders = ()
    elif only_method in {"star_qp", "auxiliary_qp"}:
        method_builders = tuple(
            item for item in method_builders if item[0] == only_method
        )

    for method, builder in method_builders:
        selected, selected_raw, attempts, reason, method_wall_s = solve_qp_method(
            method, builder, cols, domain, workload, q_vec / T, T,
            ft_vec, ft_objective, primal_scale, tolerances,
            time_limit_s, feasible_target, z_target, objective_target,
        )

        overlap_value = None
        if selected_raw.get("z_vec") is not None and compute_overlap:
            layout = selected_raw["layout"]
            z_tables = z_dict_from_vector(layout, selected_raw["z_vec"])
            overlap_value = overlap_l1_max(z_tables, cols, n)
            del z_tables

        row = {
            **common,
            "method": method,
            "selected": True,
            "attempt_index": selected["attempt_index"],
            "n_attempts": len(attempts),
            "qp_solver": selected.get("solver", ""),
            "qp_tolerance": selected["qp_tolerance"],
            "status": selected["status"],
            "passed_equivalence": selected["passed_equivalence"],
            "selection_reason": reason,
            "build_s": selected["build_s"],
            "solve_s": selected["solve_s"],
            "wall_s": selected["wall_s"],
            "method_wall_s": method_wall_s,
            "peak_rss_mib": peak_rss_mib(),
            "iterations": selected["iterations"],
            "objective": selected["objective"],
            "equality_residual": selected["equality_residual"],
            "nonneg_violation": selected["nonneg_violation"],
            "normalized_equality": selected["normalized_equality"],
            "normalized_nonneg": selected["normalized_nonneg"],
            "overlap_l1_over_n": overlap_value,
            "max_abs_z_diff_vs_ft": selected["z_diff"],
            "normalized_z_diff_vs_ft": selected["normalized_z_diff"],
            "objective_diff_vs_ft": selected["objective_diff"],
            "objective_relative_diff_vs_ft": selected[
                "objective_relative_diff"
            ],
            "rows": selected["rows"],
            "columns": selected["columns"],
            "nnz": selected["nnz"],
            "error": selected["error"],
        }
        rows.append(row)

        result["methods"][method] = {
            "selected": {
                k: v for k, v in row.items()
                if k not in {"K", "epsilon", "seed"}
            },
            "attempts": [
                {k: v for k, v in a.items() if k != "layout"}
                for a in attempts
            ],
        }

        for attempt in attempts:
            if attempt is selected:
                continue
            rows.append({
                **common,
                "method": method,
                "selected": False,
                "attempt_index": attempt["attempt_index"],
                "n_attempts": len(attempts),
                "qp_solver": attempt.get("solver", ""),
                "qp_tolerance": attempt["qp_tolerance"],
                "status": attempt["status"],
                "passed_equivalence": attempt["passed_equivalence"],
                "selection_reason": "non_selected_attempt",
                "build_s": attempt["build_s"],
                "solve_s": attempt["solve_s"],
                "wall_s": attempt["wall_s"],
                "iterations": attempt["iterations"],
                "objective": attempt["objective"],
                "equality_residual": attempt["equality_residual"],
                "nonneg_violation": attempt["nonneg_violation"],
                "normalized_equality": attempt["normalized_equality"],
                "normalized_nonneg": attempt["normalized_nonneg"],
                "overlap_l1_over_n": "",
                "max_abs_z_diff_vs_ft": attempt["z_diff"],
                "normalized_z_diff_vs_ft": attempt["normalized_z_diff"],
                "objective_diff_vs_ft": attempt["objective_diff"],
                "objective_relative_diff_vs_ft": attempt[
                    "objective_relative_diff"
                ],
                "rows": attempt["rows"],
                "columns": attempt["columns"],
                "nnz": attempt["nnz"],
                "error": attempt["error"],
            })

        selected_layout = selected_raw.get("layout")
        selected_z = selected_raw.get("z_vec")
        del selected_layout, selected_z
        gc.collect()

    ft.pop("z", None)
    ft.pop("z_vec", None)
    ft.pop("solver", None)
    gc.collect()
    return result, rows


def write_csv(rows, path, append=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or (not append)
    mode = "a" if append else "w"
    with path.open(mode, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=[64, 128, 256])
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--ft-rel", type=float, default=1e-9)
    parser.add_argument(
        "--qp-tolerances", type=float, nargs="*",
        default=[1e-10, 1e-11, 1e-12],
    )
    parser.add_argument("--time-limit-s", type=float, default=7200.0)
    parser.add_argument("--feasible-target", type=float, default=1e-8)
    parser.add_argument("--z-target", type=float, default=1e-7)
    parser.add_argument("--objective-target", type=float, default=1e-8)
    parser.add_argument("--output-dir", default=str(RESULT_DIR))
    parser.add_argument(
        "--only-method",
        choices=["all", "ftjmp", "star_qp", "auxiliary_qp"],
        default="all",
        help="Run one method in this process so peak RSS is isolated.",
    )
    parser.add_argument("--transcript-cache", default=None)
    parser.add_argument("--ft-reference", default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    csv_path = output_dir / "m6_real_transcript_summary.csv"

    for K in args.sizes:
        method_tag = "" if args.only_method == "all" else f"_{args.only_method}"
        transcript_cache = args.transcript_cache
        ft_reference = args.ft_reference
        if args.only_method != "all":
            cache_dir.mkdir(parents=True, exist_ok=True)
            if transcript_cache is None:
                transcript_cache = str(
                    cache_dir / f"transcript_k{K}_eps{args.epsilon}_seed{args.seed}.pkl"
                )
            if ft_reference is None:
                ft_reference = str(
                    cache_dir / f"ft_reference_k{K}_eps{args.epsilon}_seed{args.seed}.npz"
                )

        print(
            f"[M6] K={K} method={args.only_method} start",
            flush=True,
        )
        result, rows = run_size(
            K, args.epsilon, args.seed, args.ft_rel,
            args.qp_tolerances, args.time_limit_s,
            args.feasible_target, args.z_target, args.objective_target,
            only_method=args.only_method,
            transcript_cache=transcript_cache,
            ft_reference_path=ft_reference,
        )
        json_path = output_dir / (
            f"m6_k{K}_eps{args.epsilon}_seed{args.seed}{method_tag}.json"
        )
        json_path.write_text(json.dumps(result, indent=2, default=str))
        if args.only_method == "all":
            write_csv(rows, csv_path)
        else:
            write_csv(
                rows,
                output_dir / f"m6_k{K}_{args.only_method}_attempts.csv",
                append=False,
            )
        for row in rows:
            if row["selected"]:
                print(
                    f"K={K} {row['method']:14s} "
                    f"pass={row['passed_equivalence']} "
                    f"status={row['status']} solver={row['qp_solver']} "
                    f"tol={row['qp_tolerance']} "
                    f"build={row.get('build_s')} solve={row['solve_s']} "
                    f"wall={row.get('method_wall_s')} "
                    f"peakRSS={row.get('peak_rss_mib')} "
                    f"nzDiff={row['normalized_z_diff_vs_ft']} "
                    f"nEq={row['normalized_equality']} "
                    f"objRel={row['objective_relative_diff_vs_ft']}",
                    flush=True,
                )
        print(f"[M6] wrote {json_path}", flush=True)


if __name__ == "__main__":
    main()
