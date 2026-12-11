"""Matrix-free primal-dual gap audit on a Loans size.

One fresh subprocess per K, mirroring cert_loans_worker. The dual value and
the Helmert re-projection use only the closed-form Helmert linear maps
(adjoint, forward, block weights), never the optimization loop and never an
explicit constraint matrix. No distance-to-optimum bound is produced: the
polyhedral constant that would convert the non-negativity residual into a
distance is not computed, and the gap and delta1 are reported as diagnostics.
"""
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import numpy as np
from ftjmp.solver import FTJMP
from cert_matrixfree import certify
from loans_transcript import run_loans_transcript
from loans_workload import cell_count


def stack(d_of):
    return np.concatenate([np.asarray(d_of[C]).reshape(-1) for C in d_of])


def dual_value_matrixfree(solver, q, eta, T):
    """d(eta) through the closed-form Helmert maps; no optimization loop."""
    ay = solver.adjoint(q)
    ad = solver.adjoint(eta)
    x = {}
    for S in solver.blocks:
        if S == frozenset():
            x[S] = np.array([T])
        else:
            x[S] = (ad[S] + ay[S]) / solver.w[S]
    z_eta = solver.forward(x)
    d = sum(float(0.5 * np.sum((z_eta[C] - q[C]) ** 2)
              - np.sum(eta[C] * z_eta[C]))
            for C in solver.workload)
    return d, z_eta


def helmert_reproject(solver, z, T):
    """Equality-feasible affine re-projection with the empty block fixed at T."""
    a = solver.adjoint(z)
    xbar = {}
    for S in solver.blocks:
        if S == frozenset():
            xbar[S] = np.array([T])
        else:
            xbar[S] = a[S] / solver.w[S]
    return solver.forward(xbar)


def main():
    K = int(sys.argv[1])
    eps = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1001
    rel = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-9
    threshold = 1e-7

    tr = run_loans_transcript(eps, seed, K=K)
    total_cells = int(sum(cell_count(C) for C in tr["workload"]))

    solver = FTJMP(tr["cols"], tr["domain"], tr["workload"])
    t0 = time.time()
    z, iters, eta = solver.solve(tr["ivw"], tr["T"], rel=rel,
                                 return_eta=True)
    solve_s = time.time() - t0

    qv = stack(tr["ivw"])
    zv = stack(z)
    f_z = float(0.5 * np.sum((zv - qv) ** 2))
    d_eta, _ = dual_value_matrixfree(solver, tr["ivw"], eta, tr["T"])
    gap = f_z - d_eta

    report = certify(solver, z, tr["ivw"], eta, tr["T"], threshold)
    zbar = stack(helmert_reproject(solver, z, tr["T"]))
    delta1 = float(np.linalg.norm(zbar - zv))
    negpart = float(np.linalg.norm(np.maximum(-zbar, 0.0)))

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "K": K,
        "epsilon": eps,
        "seed": seed,
        "rel": rel,
        "n_tables": len(tr["workload"]),
        "total_cells": total_cells,
        "T": tr["T"],
        "solve_s": round(solve_s, 4),
        "iters": iters,
        "f": f_z,
        "d": d_eta,
        "gap": gap,
        "delta1": delta1,
        "negpart_zbar_norm": negpart,
        "cert_passed": report["passed"],
        "max_normalized_residual": report["max_normalized_residual"],
        "cert_normalized": report["normalized_residuals"],
        "peak_mib_including_verify": round(peak_mib, 2),
    }
    out_path = os.path.join(HERE, "results", f"gap_loans_K{K}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("K", "total_cells", "iters", "gap", "delta1",
                       "negpart_zbar_norm", "cert_passed")}, indent=2))


if __name__ == "__main__":
    main()
