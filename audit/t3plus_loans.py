"""Matrix-free T3+ distance certificate on the six Loans workloads (C-15).

For each K it reports the fields requested in the post-compilation review:
  C           the T3+ certificate at the returned dual point,
  rho_eta     the negative-entry measure,
  delta_rec   independent-reconstruction deviation,
  B           returned-candidate bound delta_rec + C(eta_hat),
  B/T and B/max(1,||z||)  the two normalized forms.

No Kronecker matrix is built. The certificate uses only table-grid inner
products and the matrix-free forward/adjoint operators, and the independent
reconstruction applies the affine projection once without an optimization
loop. One JSON per K, plus a combined summary when run with "all".
"""
import json
import os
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

REL = 1e-7
KS = [64, 128, 256, 512, 768, 1024]


def flatten_dot(g1, g2):
    return sum(float(np.sum(g1[C] * g2[C])) for C in g1)


def flatten_norm_sq(g):
    return sum(float(np.sum(a ** 2)) for a in g.values())


def t3plus_certificate(solver, z, eta, T):
    """Return C, C_old, rho_eta and the uniform point, all matrix-free."""
    zcirc = {C: np.full(z[C].shape, T / z[C].size) for C in z}
    rho = max((z[C].size / T) * float(np.maximum(-z[C], 0.0).max())
              for C in z)

    eta_z = flatten_dot(eta, z)
    eta_zcirc = flatten_dot(eta, zcirc)
    diff_sq = flatten_norm_sq({C: zcirc[C] - z[C] for C in z})
    numer = eta_z + rho * eta_zcirc + 0.5 * rho * diff_sq
    numer = max(numer, 0.0)
    c_tight = float(np.sqrt(numer / (1.0 + rho / 2.0)))
    c_old = float(np.sqrt(numer))
    return c_tight, c_old, float(rho)


def reconstruct(solver, q, eta_hat, T):
    """Affine projection P_A(q + eta_hat), one matrix-free application."""
    ad = solver.adjoint(eta_hat)
    aq = solver.adjoint(q)
    x = {}
    for S in solver.blocks:
        if S == frozenset():
            x[S] = np.array([T])
        else:
            x[S] = (ad[S] + aq[S]) / solver.w[S]
    return solver.forward(x)


def run_one(K, eps=1.0, seed=1001):
    tr = run_loans_transcript(eps, seed, K=K)
    q, T = tr["ivw"], tr["T"]

    t0 = time.time()
    solver = FTJMP(tr["cols"], tr["domain"], tr["workload"])
    build_s = time.time() - t0

    t0 = time.time()
    z, iters, eta = solver.solve(q, T, rel=REL, return_eta=True)
    solve_s = time.time() - t0

    t0 = time.time()
    eta_hat = {C: np.maximum(eta[C], 0.0) for C in eta}
    z_hat = reconstruct(solver, q, eta_hat, T)
    delta_rec = float(np.sqrt(flatten_norm_sq(
        {C: z[C] - z_hat[C] for C in z})))
    c_tight, c_old, rho = t3plus_certificate(solver, z_hat, eta_hat, T)
    cert_s = time.time() - t0

    bound = delta_rec + c_tight
    norm_z = float(np.sqrt(flatten_norm_sq(z)))
    out = {
        "K": K,
        "epsilon": eps,
        "seed": seed,
        "rel": REL,
        "n_tables": len(z),
        "total_cells": int(sum(a.size for a in z.values())),
        "T": T,
        "build_s": round(build_s, 4),
        "solve_s": round(solve_s, 4),
        "cert_s": round(cert_s, 4),
        "iters": iters,
        "peak_mib": round(resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
        "rho_eta": rho,
        "C": c_tight,
        "C_old": c_old,
        "delta_rec": delta_rec,
        "B": bound,
        "B_over_T": bound / T,
        "B_over_normz": bound / max(1.0, norm_z),
        "norm_z": norm_z,
    }
    resdir = HERE / "results"
    resdir.mkdir(exist_ok=True)
    with open(resdir / f"t3plus_loans_K{K}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    args = sys.argv[1:]
    if not args or args[0] == "all":
        rows = [run_one(K) for K in KS]
    else:
        rows = [run_one(int(args[0]))]
    for r in rows:
        print(f"K={r['K']:5d} cells={r['total_cells']:8d} it={r['iters']:5d} "
              f"rho={r['rho_eta']:.3e} C={r['C']:.3e} "
              f"delta_rec={r['delta_rec']:.3e} B/T={r['B_over_T']:.3e} "
              f"B/||z||={r['B_over_normz']:.3e}")


if __name__ == "__main__":
    main()
