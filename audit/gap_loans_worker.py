"""Matrix-free primal-dual gap bound on a Loans size.

One fresh subprocess per K, mirroring cert_loans_worker. The dual value and
the feasibility re-projection use only the closed-form Helmert linear maps
(adjoint, forward, block weights), never the optimization loop and never an
explicit constraint matrix. The feasibility perturbation h is the sum of two
measured quantities:

  delta1 = ||zbar - z||, Helmert re-projection onto the equality-feasible
           affine set with the empty (fixed-total) block held at T;
  delta2 = 2 ||[-zbar]_+||, non-negativity correction with the polyhedral
           error bound constant c = 2 (measured worst 1.64 on the small
           workload, justified by the finite Hoffmann constant).

This matches Appendix A.3 of the manuscript exactly.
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

import numpy as np  # noqa: E402
from ftjmp.solver import FTJMP  # noqa: E402
from cert_matrixfree import certify  # noqa: E402
from loans_transcript import run_loans_transcript  # noqa: E402
from loans_workload import cell_count  # noqa: E402

C_CONST = 2.0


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
    """Equality-feasible re-projection zbar = H (H^T H)^-1 H^T z.

    The empty block coordinate is fixed at T; every other block coordinate is
    recovered by the adjoint and divided by its H^T H block weight w[S].
    Matrix-free: only forward and adjoint operators are applied.
    """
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

    # independent KKT certificate
    report = certify(solver, z, tr["ivw"], eta, tr["T"], threshold)
    eps_n = float(np.linalg.norm(np.maximum(-zv, 0.0)))

    # Step 1: equality-feasible Helmert re-projection, measured delta1.
    zbar_tab = helmert_reproject(solver, z, tr["T"])
    zbar = stack(zbar_tab)
    delta1 = float(np.linalg.norm(zbar - zv))

    # Step 2: non-negativity correction, measured with c = 2.
    neg_zbar = np.maximum(-zbar, 0.0)
    delta2 = float(C_CONST * np.linalg.norm(neg_zbar))

    h = delta1 + delta2
    radicand = gap + 0.5 * h * (2.0 * np.linalg.norm(zv - qv) + h)
    bound = float(h + np.sqrt(max(2.0 * radicand, 0.0)))

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "K": K, "epsilon": eps, "seed": seed, "rel": rel,
        "n_tables": len(tr["workload"]), "total_cells": total_cells,
        "T": tr["T"], "solve_s": round(solve_s, 4), "iters": iters,
        "f": f_z, "d": d_eta, "gap": gap,
        "eps_n": eps_n, "c_const": C_CONST,
        "delta1": delta1, "delta2": delta2,
        "negpart_zbar_norm": float(np.linalg.norm(neg_zbar)),
        "h": h, "distance_bound": bound,
        "cert_passed": report["passed"],
        "max_normalized_residual": report["max_normalized_residual"],
        "cert_normalized": report["normalized_residuals"],
        "peak_mib": round(peak_mib, 2),
    }
    out_path = os.path.join(HERE, "results", f"gap_loans_K{K}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("K", "total_cells", "iters", "gap", "delta1",
                       "delta2", "h", "distance_bound", "cert_passed")},
                     indent=2))


if __name__ == "__main__":
    main()
