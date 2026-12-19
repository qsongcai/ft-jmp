"""M5: one-solve full audit for a large Loans workload.

The archived K=1660 run recorded only the T3+ scalar certificate and solver
memory.  This driver deliberately performs the expensive solve once and keeps
the quantities needed for all R23 M5 checks in the same process:

* independent six-part matrix-free KKT verification;
* T3/T3+ and segment/first-order-gap certificates;
* uniform-segment release repair and its displacement;
* optional marginal utility against the reconstructed true tables;
* solve-phase RSS sampling and process peak RSS;
* optional state archival for offline inspection.

This is a numerical audit, not a directed-rounding interval certificate.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import resource
import subprocess
import sys
import threading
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
from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import overlap_discrepancies, utility  # noqa: E402
from loans_transcript import run_loans_transcript  # noqa: E402
from radial_repair_qp import negative_rho  # noqa: E402

CLIP_TOL = 1e-8


def flatten_dot(a, b):
    return float(sum(np.sum(a[C] * b[C]) for C in a))


def flatten_norm_sq(a):
    return float(sum(np.sum(np.asarray(x) ** 2) for x in a.values()))


def flatten_diff_norm(a, b):
    return float(np.sqrt(sum(
        np.sum((np.asarray(a[C]) - np.asarray(b[C])) ** 2) for C in a
    )))


def rss_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


class RssSampler(threading.Thread):
    def __init__(self, interval_s=1.0):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self.peak_mib = rss_mib() or 0.0

    def run(self):
        while not self._stop_event.wait(self.interval_s):
            value = rss_mib()
            if value is not None:
                self.peak_mib = max(self.peak_mib, value)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5.0)
        return self.peak_mib


def git_metadata():
    def run(args):
        try:
            return subprocess.check_output(
                args, cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (subprocess.SubprocessError, OSError):
            return None

    return {
        "git_head": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain"])),
        "git_diff_sha256": run(["bash", "-lc", "git diff --binary | sha256sum | cut -d' ' -f1"]),
    }


def reconstruct(solver, q, eta, T):
    eta_plus = {C: np.maximum(eta[C], 0.0) for C in eta}
    aq = solver.adjoint(q)
    ad = solver.adjoint(eta_plus)
    dual_block = {}
    for S in solver.blocks:
        if S == frozenset():
            dual_block[S] = np.array([T])
        else:
            dual_block[S] = (aq[S] + ad[S]) / solver.w[S]
    return solver.forward(dual_block), eta_plus


def segment_quantities(z, eta, T):
    workload = list(z)
    z0 = {C: np.full(z[C].shape, T / z[C].size, dtype=np.float64)
          for C in workload}
    rho = float(negative_rho(z, workload, T))
    h_sq = flatten_norm_sq({C: z0[C] - z[C] for C in workload})
    h = float(np.sqrt(max(h_sq, 0.0)))

    eta_z = flatten_dot(eta, z)
    eta_z0 = flatten_dot(eta, z0)
    b_raw = (eta_z + rho * eta_z0) / (1.0 + rho)
    b_clipped = bool(-CLIP_TOL <= b_raw < 0.0)
    b = 0.0 if b_clipped else max(float(b_raw), 0.0)

    a = rho / (1.0 + rho) * h
    c_current_sq = (
        2.0 * (1.0 + rho) * b + rho * h_sq
    ) / (2.0 + rho)
    c_current = float(np.sqrt(max(c_current_sq, 0.0)))
    c_seg = 0.5 * (a + np.sqrt(max(a * a + 4.0 * b, 0.0)))
    g_seg = a + np.sqrt(max(a * a + 2.0 * b, 0.0))

    release = {
        C: (z[C] + rho * z0[C]) / (1.0 + rho) for C in workload
    }
    displacement = a
    return {
        "rho_segment": rho,
        "h_uniform_distance": h,
        "eta_dot_z": eta_z,
        "eta_dot_z0": eta_z0,
        "b_raw": float(b_raw),
        "b_reported": b,
        "b_clipped": b_clipped,
        "a_repair": float(a),
        "C_current": c_current,
        "C_seg": float(c_seg),
        "G_seg": float(g_seg),
        "C_best_diagnostic": float(min(c_current, c_seg, g_seg)),
        "release": release,
        "release_displacement_l2": float(displacement),
        "release_displacement_over_T": float(displacement / T) if T > 0 else None,
        "release_displacement_over_norm_z": float(
            displacement / max(1.0, np.sqrt(flatten_norm_sq(z)))
        ),
    }


def overlap_l1_max(tables, cols, n):
    values = overlap_discrepancies(tables, cols, n)
    return float(np.max(values)) if len(values) else 0.0


def min_cell(tables):
    return min(float(np.min(x)) for x in tables.values())


def count_negative(tables):
    return int(sum(int(np.count_nonzero(x < 0.0)) for x in tables.values()))


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def run(K, epsilon, seed, rel, output_dir, save_state, compute_utility):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y%m%d_%H%M%S")
    result_path = output_dir / f"m5_k{K}_eps{epsilon}_seed{seed}_{started}.json"
    state_path = output_dir / f"m5_k{K}_eps{epsilon}_seed{seed}_{started}_state.pkl"

    wall_start = time.perf_counter()
    rss_before_transcript = rss_mib()
    tr_start = time.perf_counter()
    tr = run_loans_transcript(epsilon, seed, K=K)
    transcript_s = time.perf_counter() - tr_start
    q, T, true, n = tr["ivw"], tr["T"], tr["true"], tr["n"]
    cols, domain, workload = tr["cols"], tr["domain"], tr["workload"]
    rss_after_transcript = rss_mib()

    build_start = time.perf_counter()
    solver = FTJMP(cols, domain, workload)
    build_s = time.perf_counter() - build_start

    sampler = RssSampler(1.0)
    sampler.start()
    solve_start = time.perf_counter()
    z_returned, iterations, eta = solver.solve(
        q, T, rel=rel, return_eta=True
    )
    solve_s = time.perf_counter() - solve_start
    solve_rss_peak_sampled = sampler.stop()
    rss_after_solve = rss_mib()
    peak_rss_mib = float(resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024.0)

    rec_start = time.perf_counter()
    z_affine, eta_plus = reconstruct(solver, q, eta, T)
    reconstruct_s = time.perf_counter() - rec_start
    delta_rec = flatten_diff_norm(z_returned, z_affine)

    cert_start = time.perf_counter()
    kkt = certify(solver, z_affine, q, eta_plus, T, threshold=rel)
    cert_s = time.perf_counter() - cert_start

    seg_start = time.perf_counter()
    seg = segment_quantities(z_affine, eta_plus, T)
    z_release = seg.pop("release")
    seg_s = time.perf_counter() - seg_start

    release_check_start = time.perf_counter()
    release_fields = {
        "release_min_cell": min_cell(z_release),
        "release_negative_cells": count_negative(z_release),
        "release_max_total_error": max(
            abs(float(x.sum()) - T) for x in z_release.values()
        ),
        "release_overlap_l1_over_n": overlap_l1_max(z_release, cols, n),
        "affine_min_cell": min_cell(z_affine),
        "affine_negative_cells": count_negative(z_affine),
        "affine_max_total_error": max(
            abs(float(x.sum()) - T) for x in z_affine.values()
        ),
        "affine_overlap_l1_over_n": overlap_l1_max(z_affine, cols, n),
    }
    release_check_s = time.perf_counter() - release_check_start

    utility_fields = {}
    utility_s = 0.0
    if compute_utility:
        utility_start = time.perf_counter()
        u_affine = utility(z_affine, true, n)
        u_release = utility(z_release, true, n)
        utility_s = time.perf_counter() - utility_start
        utility_fields = {
            "affine_mean_l1": u_affine["mean_l1"],
            "affine_mean_l2": u_affine["mean_l2"],
            "release_mean_l1": u_release["mean_l1"],
            "release_mean_l2": u_release["mean_l2"],
            "release_minus_affine_mean_l1": (
                u_release["mean_l1"] - u_affine["mean_l1"]
            ),
            "release_minus_affine_mean_l2": (
                u_release["mean_l2"] - u_affine["mean_l2"]
            ),
        }

    q_norm = float(np.sqrt(flatten_norm_sq(q)))
    z_norm = float(np.sqrt(flatten_norm_sq(z_affine)))
    result = {
        **git_metadata(),
        "script": str(Path(__file__).resolve()),
        "K": K,
        "epsilon": epsilon,
        "seed": seed,
        "solver_rel": rel,
        "n": n,
        "T": T,
        "n_tables": len(z_affine),
        "total_cells": int(sum(x.size for x in z_affine.values())),
        "iterations": int(iterations),
        "timings_s": {
            "total_wall": time.perf_counter() - wall_start,
            "transcript": transcript_s,
            "build": build_s,
            "solve": solve_s,
            "reconstruct": reconstruct_s,
            "kkt_and_overlap": cert_s,
            "segment": seg_s,
            "release_checks": release_check_s,
            "utility": utility_s,
        },
        "memory_mib": {
            "rss_before_transcript": rss_before_transcript,
            "rss_after_transcript": rss_after_transcript,
            "rss_after_solve": rss_after_solve,
            "solve_sampled_peak_rss": solve_rss_peak_sampled,
            "process_peak_rss": peak_rss_mib,
            "sampler_interval_s": 1.0,
            "note": "process_peak_rss includes transcript/AIM; sampled peak starts after model build and ends after solve.",
        },
        "delta_reconstruction_l2": delta_rec,
        "q_norm": q_norm,
        "z_norm": z_norm,
        "objective_affine": 0.5 * flatten_norm_sq({
            C: z_affine[C] - q[C] for C in q
        }),
        "objective_release": 0.5 * flatten_norm_sq({
            C: z_release[C] - q[C] for C in q
        }),
        **seg,
        **release_fields,
        **utility_fields,
        "kkt": kkt,
        "state_pickle": None,
    }

    if save_state:
        with state_path.open("wb") as handle:
            pickle.dump({
                "q": q,
                "z_returned": z_returned,
                "z_affine": z_affine,
                "z_release": z_release,
                "eta": eta_plus,
                "T": T,
                "cols": cols,
                "domain": domain,
                "workload": workload,
                "result_without_state": result,
            }, handle, protocol=4)
        result["state_pickle"] = str(state_path)

    result_path.write_text(json.dumps(json_safe(result), indent=2))
    latest_path = output_dir / f"m5_k{K}_latest.json"
    latest_path.write_text(json.dumps(json_safe(result), indent=2))
    print(json.dumps(json_safe({
        "result": str(result_path),
        "state": str(state_path) if save_state else None,
        "solve_s": solve_s,
        "peak_rss_mib": peak_rss_mib,
        "kkt_max_normalized": kkt["max_normalized_residual"],
        "C_current": seg["C_current"],
        "C_seg": seg["C_seg"],
        "G_seg": seg["G_seg"],
        "release_displacement_l2": seg["release_displacement_l2"],
    }), indent=2), flush=True)
    return result_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=1660)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--rel", type=float, default=1e-7)
    parser.add_argument(
        "--output-dir",
        default=str(HERE / "results" / "m5_full_audit"),
    )
    parser.add_argument("--no-state", action="store_true")
    parser.add_argument("--no-utility", action="store_true")
    args = parser.parse_args()
    run(
        K=args.K,
        epsilon=args.epsilon,
        seed=args.seed,
        rel=args.rel,
        output_dir=args.output_dir,
        save_state=not args.no_state,
        compute_utility=not args.no_utility,
    )


if __name__ == "__main__":
    main()
