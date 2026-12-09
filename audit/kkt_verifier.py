"""Independent KKT verifier for FT-JMP.

The verifier never calls the matrix-free projection solver. Given a candidate
table group and the original IVW transcript, it:

  1. measures primal feasibility directly from the explicit equalities,
  2. solves the dual problem independently with accelerated gradient ascent
     on the dense (small-instance) matrix, recovering equality multipliers y,
  3. forms non-negativity multipliers s and checks sign and complementarity,
  4. reports the dual lower bound and the primal-dual gap.

Primal:   min 1/2||z-q||^2  s.t. Az=b, z>=0.
Dual:      max d(y)= y^T b + 1/2||q||^2 - 1/2 || (A^T y + q)_+ ||^2,
           (v)_+=max(v,0).
Gradient:  nabla d = b - A (A^T y + q)_+,  L-Lipschitz with L = ||A||_2^2.

KKT sign convention for L = 1/2||z-q||^2 - y^T(Az-b) - s^T z, s >= 0:
  stationarity  g - A^T y - s = 0,  g = z - q
  complementarity  z_i s_i = 0.
"""
import numpy as np

from explicit_model import ExplicitModel


def _solve_dual(A, b, q, max_iter=50000, tol=1e-12):
    """Accelerated gradient ascent on the concave dual.

    d(y) = y^T b + 1/2||q||^2 - 1/2|| (A^T y + q)_+ ||^2
    grad d = b - A (A^T y + q)_+,  L-Lipschitz with L = ||A||_2^2.
    """
    sigma1 = np.linalg.svd(A, compute_uv=False)[0]
    step = 1.0 / (sigma1 ** 2)

    y = np.zeros(A.shape[0])
    yprev = y.copy()
    t = 1.0

    def grad(v):
        return b - A @ np.maximum(A.T @ v + q, 0.0)

    def dual(v):
        return (v @ b + 0.5 * q @ q
                - 0.5 * np.sum(np.maximum(A.T @ v + q, 0.0) ** 2))

    for _ in range(max_iter):
        ynew = (y + (t - 1.0) / t * (y - yprev)) + step * grad(y)
        # adaptive restart: the positive-part kink otherwise stalls plain FISTA
        if (y - yprev) @ (ynew - y) > 0:
            t = 1.0
            yprev = y
            ynew = y + step * grad(y)
        tnew = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        if np.max(np.abs(grad(ynew))) <= tol:
            y = ynew
            break
        yprev, y, t = y, ynew, tnew

    return y, dual(y)


def verify(cols, domain, workload, T, candidate, ivw, verbose=True):
    model = ExplicitModel(cols, domain, workload, T)
    z = model.flatten(candidate)
    q = model.flatten(ivw)
    A = model.A.toarray()

    primal = model.primal_residuals(z)
    g = z - q

    # independent dual solve, then non-negativity multipliers
    y, dual_lb = _solve_dual(A, model.b, q)
    s = g - A.T @ y
    stationarity = float(np.max(np.abs(g - A.T @ y - s)))

    primal_obj = 0.5 * float(np.sum((z - q) ** 2))
    gap = primal_obj - dual_lb
    gap_over_T2 = gap / max(T ** 2, 1e-12)

    report = {
        "n_cells": model.d,
        "n_equality_rows": A.shape[0],
        "equality_rank": model.rank(),
        "redundant_rows": A.shape[0] - model.rank(),
        "max_total_error": primal["max_total_error"],
        "max_overlap_error": primal["max_overlap_error"],
        "max_nonneg_violation": primal["max_nonneg_violation"],
        "stationarity_residual": stationarity,
        "dual_sign_violation": float(np.maximum(-s, 0.0).max()),
        "complementarity_residual": float(np.max(np.abs(z * s))),
        "primal_objective": primal_obj,
        "dual_lower_bound": float(dual_lb),
        "duality_gap": float(gap),
        "gap_over_T2": float(gap_over_T2),
    }
    if verbose:
        _print(report)
    return report, model


def _print(r):
    print("=" * 64)
    print("Independent KKT verification (solver not invoked)")
    print("-" * 64)
    print(f"cells={r['n_cells']}  equality rows={r['n_equality_rows']} "
          f"rank={r['equality_rank']}  redundant={r['redundant_rows']}")
    print("-- primal feasibility (infinity norm) --")
    print(f"  max per-table total error      : {r['max_total_error']:.3e}")
    print(f"  max overlap error              : {r['max_overlap_error']:.3e}")
    print(f"  max non-negativity violation   : {r['max_nonneg_violation']:.3e}")
    print("-- dual and stationarity --")
    print(f"  stationarity residual          : {r['stationarity_residual']:.3e}")
    print(f"  dual sign violation  s >= 0    : {r['dual_sign_violation']:.3e}")
    print(f"  complementarity  z*s           : {r['complementarity_residual']:.3e}")
    print("-- objective --")
    print(f"  primal objective               : {r['primal_objective']:.6e}")
    print(f"  dual lower bound               : {r['dual_lower_bound']:.6e}")
    print(f"  duality gap (abs / over T^2)   : {r['duality_gap']:.3e} / "
          f"{r['gap_over_T2']:.3e}")
    print("=" * 64)
