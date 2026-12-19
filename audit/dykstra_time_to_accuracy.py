"""Unified time-to-accuracy comparison on Loans sizes.

Three matrix-free dual methods solve the SAME cached transcript per K:

  apg      FISTA momentum with adaptive restart (FT-JMP default)
  fista    FISTA momentum without adaptive restart
  fixed    plain dual fixed point, no momentum and no restart; this is the
           iteration that Remark 2 relates to two-set Dykstra under the
           stated initialization.

Both methods share:
  * FTJMP Helmert operators, initial point eta=0 and total T,
  * checkpoint period 50 and primal-movement tolerance rel=1e-9,
  * the independent KKT verifier threshold 1e-7 at acceptance,
  * the matrix-free a posteriori certificate C(eta) at every checkpoint.

Certificate evaluation and KKT verification are timed separately and are
not counted in the pure iteration solve time.  A run exits as:

  certified   movement criterion met and independent KKT passed
  kkt_fail    movement criterion met but KKT did not pass before the cap
  iter_cap    iteration cap reached
  time_cap    wall-clock cap reached

Outputs per K and method:
  results/dykstra_accuracy_K<K>_<method>.json
  results/dykstra_accuracy_K<K>_<method>_trace.csv

The script never builds a Kronecker matrix and uses one thread per process;
the parallel driver starts one K per process.
"""
import argparse
import csv
import json
import os
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from loans_transcript import run_loans_transcript  # noqa: E402
from cert_matrixfree import certify  # noqa: E402
from t3plus_loans import (  # noqa: E402
    t3plus_certificate,
    flatten_norm_sq,
)

REL = 1e-9
CHECK_EVERY = 50
KKT_THRESHOLD = 1e-7
MAX_ITER = 20000
MAX_WALL_S = 7200.0
EPS = 1.0
SEED = 1001

CERT_LEVELS = [1e-1, 1e-2, 5e-3, 1e-3]

# Archived seed-1001 transcripts. Regeneration is accepted only when these
# identifying dimensions and clipped totals agree to floating-point noise.
EXPECTED_TRANSCRIPTS = {
    128: {"n_tables": 128, "total_cells": 22753, "T": 42610.7142715839},
    256: {"n_tables": 256, "total_cells": 92891, "T": 42441.25620832665},
    512: {"n_tables": 512, "total_cells": 386453, "T": 43043.467969086516},
}


def transcript_cache(K):
    resdir = HERE / "results"
    resdir.mkdir(exist_ok=True)
    path = resdir / f"loans_transcript_K{K}_eps{EPS}_seed{SEED}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    tr = run_loans_transcript(EPS, SEED, K=K)
    blob = {
        "q": tr["ivw"],
        "T": tr["T"],
        "cols": tr["cols"],
        "domain": tr["domain"],
        "workload": [tuple(sorted(t)) for t in tr["workload"]],
    }
    with open(path, "wb") as f:
        pickle.dump(blob, f)
    return blob


def x_from_eta(solver, q, T, point):
    aq = solver.adjoint(q)
    ad = solver.adjoint(point)
    x = {}
    for S in solver.blocks:
        if S == frozenset():
            x[S] = np.array([T])
        else:
            x[S] = (ad[S] + aq[S]) / solver.w[S]
    return x


def primal_from_eta(solver, q, T, eta):
    return solver.forward(x_from_eta(solver, q, T, eta))


def certificate_ratio(solver, q, T, eta, z):
    """C is the bound at z reconstructed directly from eta, so delta_rec=0."""
    c_tight, _c_old, rho = t3plus_certificate(solver, z, eta, T)
    norm_z = float(np.sqrt(flatten_norm_sq(z)))
    return c_tight, rho, norm_z, c_tight / max(1.0, norm_z)


def kkt_report(solver, z, q, eta, T):
    rep = certify(solver, z, q, eta, T, threshold=KKT_THRESHOLD)
    keep = {
        "passed": rep["passed"],
        "max_normalized_residual": rep["max_normalized_residual"],
        "normalized_residuals": rep["normalized_residuals"],
        "max_total_error": rep["max_total_error"],
        "max_overlap_error": rep["max_overlap_error"],
        "certificate_type": rep["certificate_type"],
    }
    return keep


def run(K, method, tag=""):
    assert method in ("apg", "fista", "fixed")
    tr = transcript_cache(K)
    q, T = tr["q"], tr["T"]
    workload = [frozenset(t) for t in tr["workload"]]
    total_cells = int(sum(q[C].size for C in workload))
    if K in EXPECTED_TRANSCRIPTS:
        expected = EXPECTED_TRANSCRIPTS[K]
        if len(workload) != expected["n_tables"] or total_cells != expected["total_cells"]:
            raise RuntimeError(
                f"Transcript dimension mismatch for K={K}: "
                f"got ({len(workload)}, {total_cells}), "
                f"expected ({expected['n_tables']}, {expected['total_cells']})"
            )
        if not np.isclose(T, expected["T"], rtol=0.0, atol=1e-8):
            raise RuntimeError(
                f"Transcript total mismatch for K={K}: got {T!r}, "
                f"expected {expected['T']!r}"
            )

    t_build0 = time.perf_counter()
    solver = FTJMP(tr["cols"], tr["domain"], workload)
    build_s = time.perf_counter() - t_build0

    eta = {C: np.zeros_like(q[C]) for C in workload}
    v = {C: z.copy() for C, z in eta.items()}
    t_mom = 1.0

    prev_z = None
    trace = []
    restart_count = 0
    restart_iters = []
    trace_fields = [
        "iter", "wall_s", "iter_compute_s", "movement", "feas",
        "rho", "C", "C_over_normz", "restarts",
    ]
    resdir = HERE / "results"
    resdir.mkdir(exist_ok=True)
    tag_suffix = f"_{tag}" if tag else ""
    trace_path = resdir / (
        f"dykstra_accuracy_K{K}_{method}{tag_suffix}_trace.csv"
    )
    # Append checkpoints so a host reboot or external kill leaves a usable
    # time-to-threshold trace. The complete trace is rewritten at normal exit.
    with open(trace_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=trace_fields).writeheader()

    first_cross = {f"cert_le_{lv:g}": None for lv in CERT_LEVELS}
    stop_reason = "iter_cap"
    kkt = None
    C = rho = c_ratio = norm_z = None
    movement = feas = None

    iter_s = 0.0
    eval_s = 0.0
    wall0 = time.perf_counter()
    k = 0
    while k < MAX_ITER:
        t_it0 = time.perf_counter()

        if method in ("apg", "fista"):
            x = x_from_eta(solver, q, T, v)
            grad = solver.forward(x)
            new_eta = {
                C: np.clip(v[C] - grad[C], 0.0, None) for C in workload
            }
            dot = sum(
                float(np.sum(
                    (v[C] - new_eta[C]) * (new_eta[C] - eta[C])
                ))
                for C in workload
            )
            if method == "apg" and dot > 0:
                t_new = 1.0
                v_new = new_eta
                restart_count += 1
                restart_iters.append(k + 1)
            else:
                t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_mom * t_mom)) / 2.0
                v_new = {
                    C: new_eta[C]
                    + (t_mom - 1.0) / t_new * (new_eta[C] - eta[C])
                    for C in workload
                }
            eta, v, t_mom = new_eta, v_new, t_new
        else:
            x = x_from_eta(solver, q, T, eta)
            grad = solver.forward(x)
            eta = {
                C: np.clip(eta[C] - grad[C], 0.0, None) for C in workload
            }

        k += 1
        iter_s += time.perf_counter() - t_it0

        if k % CHECK_EVERY != 0:
            continue

        t_ev0 = time.perf_counter()
        z = primal_from_eta(solver, q, T, eta)
        scale = max(float(np.max(np.abs(z[C]))) for C in workload) + 1.0
        feas = min(float(np.min(z[C])) for C in workload)
        if prev_z is None:
            movement = np.inf
        else:
            movement = max(
                float(np.max(np.abs(z[C] - prev_z[C]))) for C in workload
            )
        C, rho, norm_z, c_ratio = certificate_ratio(solver, q, T, eta, z)
        elapsed = time.perf_counter() - wall0
        eval_s += time.perf_counter() - t_ev0

        for lv in CERT_LEVELS:
            key = f"cert_le_{lv:g}"
            if first_cross[key] is None and c_ratio <= lv:
                first_cross[key] = {
                    "iter": k,
                    "elapsed_s": round(elapsed, 3),
                }

        trace.append({
            "iter": k,
            "wall_s": round(elapsed, 3),
            "iter_compute_s": round(iter_s, 3),
            "movement": movement if np.isfinite(movement) else "",
            "feas": feas,
            "rho": rho,
            "C": C,
            "C_over_normz": c_ratio,
            "restarts": restart_count,
        })
        with open(trace_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=trace_fields).writerow(trace[-1])
        prev_z = z

        movement_ok = (
            prev_z is not None
            and movement <= REL * scale
            and feas >= -REL * scale
        )
        wall_hit = elapsed >= MAX_WALL_S

        if movement_ok or wall_hit or k >= MAX_ITER:
            t_kkt0 = time.perf_counter()
            kkt = kkt_report(solver, z, q, eta, T)
            eval_s += time.perf_counter() - t_kkt0

            if movement_ok and kkt["passed"]:
                stop_reason = "certified"
                break
            if wall_hit:
                stop_reason = "time_cap"
                break
            if k >= MAX_ITER:
                stop_reason = "iter_cap" if not movement_ok else "kkt_fail"
                break
            # movement criterion met but KKT failed: keep iterating.

    total_s = time.perf_counter() - wall0
    if z is None:
        z = primal_from_eta(solver, q, T, eta)
        C, rho, norm_z, c_ratio = certificate_ratio(solver, q, T, eta, z)
    if kkt is None:
        t_kkt0 = time.perf_counter()
        kkt = kkt_report(solver, z, q, eta, T)
        eval_s += time.perf_counter() - t_kkt0
        if stop_reason == "iter_cap" and kkt["passed"]:
            stop_reason = "certified_at_cap"

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "K": K,
        "method": method,
        "run_tag": tag,
        "epsilon": EPS,
        "seed": SEED,
        "rel_movement": REL,
        "kkt_threshold": KKT_THRESHOLD,
        "check_every": CHECK_EVERY,
        "max_iter": MAX_ITER,
        "max_wall_s": MAX_WALL_S,
        "n_tables": len(workload),
        "total_cells": int(sum(z[C].size for C in z)),
        "T": T,
        "build_s": round(build_s, 4),
        "iter_compute_s": round(iter_s, 3),
        "checkpoint_eval_s": round(eval_s, 3),
        "wall_s": round(total_s, 3),
        "iters": k,
        "restart_count": restart_count,
        "restart_iters": restart_iters,
        "stop_reason": stop_reason,
        "final_movement": movement,
        "final_feas": feas,
        "rho_eta": rho,
        "C": C,
        "norm_z": norm_z,
        "C_over_normz": c_ratio,
        "peak_mib": round(peak_mib, 2),
        "cert_first_crossing": first_cross,
        "kkt": kkt,
    }

    with open(
        resdir / f"dykstra_accuracy_K{K}_{method}{tag_suffix}.json", "w"
    ) as f:
        json.dump(out, f, indent=2)
    with open(trace_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=trace_fields)
        w.writeheader()
        w.writerows(trace)

    print(json.dumps({
        "K": K,
        "method": method,
        "stop": stop_reason,
        "iters": k,
        "restarts": restart_count,
        "wall_s": round(total_s, 1),
        "C_over_normz": c_ratio,
        "kkt_max": kkt["max_normalized_residual"],
        "kkt_pass": kkt["passed"],
    }), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("K", type=int)
    ap.add_argument("method", choices=["apg", "fista", "fixed"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    run(args.K, args.method, args.tag)
