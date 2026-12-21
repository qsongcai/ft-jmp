"""Matrix-free production certificate for FT-JMP.

This program never calls the projection solver's optimization loop. Given a
candidate table group z, the non-negativity multipliers eta returned by the
solver, the original IVW transcript q and the published total T, it checks the
KKT conditions directly on the table grids:

  1. per-table totals, by direct summation,
  2. overlap consistency, by marginalizing every table to all of its nonempty
     subsets and taking the per-cell range across all sources sharing a
     marginal, including nested released tables,
  3. non-negativity,
  4. dual feasibility eta >= 0,
  5. complementarity |z * eta| = 0,
  6. stationarity on the free directions, adjoint(z - q - eta) = 0.

Only the Helmert forward/adjoint linear operators are reused for the last
check; no Kronecker matrix is built and solve() is not invoked.
"""
from itertools import combinations

import numpy as np


def _marginalize(table, ord_attrs, target):
    axes = tuple(i for i, a in enumerate(ord_attrs) if a not in target)
    return table.sum(axis=axes) if axes else table


def certify(solver, z, q, eta, T, threshold=1e-7):
    # 1. per-table totals, direct summation
    total_errors = [float(np.abs(z[C].sum() - T)) for C in z]
    max_total_error = max(total_errors)

    # 2. overlap consistency. For each shared marginal J, the largest pairwise
    # L-infinity discrepancy is max_s m_s[cell] - min_s m_s[cell]. Enumerating
    # all subsets, including each maximal clique itself, also handles nested
    # released tables such as {A,B} and {A}.
    marginal_min = {}
    marginal_max = {}
    for C in z:
        ord_c = solver._ord_C(C)
        for r in range(1, len(ord_c) + 1):
            for subset in combinations(ord_c, r):
                J = frozenset(subset)
                marg = _marginalize(z[C], ord_c, J)
                if J not in marginal_min:
                    marginal_min[J] = marg.copy()
                    marginal_max[J] = marg.copy()
                else:
                    marginal_min[J] = np.minimum(marginal_min[J], marg)
                    marginal_max[J] = np.maximum(marginal_max[J], marg)

    max_overlap_error = 0.0
    for J, lo in marginal_min.items():
        max_overlap_error = max(
            max_overlap_error,
            float(np.max(marginal_max[J] - lo)))

    # 3. non-negativity and 4. dual feasibility.  The worst violation is the
    # most negative cell over all tables, not the largest per-table minimum:
    # taking max of per-table minima would let a single nonnegative table mask
    # a violation in another block.
    min_z = min(float(np.min(z[C])) for C in z)
    max_nonneg_violation = max(0.0, -min_z)
    min_eta = min(float(np.min(eta[C])) for C in eta)
    max_dual_violation = max(0.0, -min_eta)

    # 5. complementarity
    complementarity = max(float(np.abs(z[C] * eta[C]).max()) for C in z)

    # 6. stationarity on free directions, matrix-free adjoint. The empty block
    # is the fixed-total equality direction and is excluded; its residual is
    # absorbed by the equality multiplier. When T == 0, non-negativity and the
    # zero per-table total pin the unique feasible point to the origin, but the
    # affine equality set still carries nonzero free directions, so without
    # constructing multipliers the stationarity condition is not tested and a
    # direct feasibility certificate is issued instead of a full KKT claim.
    certificate_type = "kkt"
    if T == 0.0:
        stationarity = None
        certificate_type = "direct_feasibility"
    else:
        residual = {C: z[C] - q[C] - eta[C] for C in z}
        adj = solver.adjoint(residual)
        free_residuals = [
            float(np.abs(adj[S]).max())
            for S in adj if S != frozenset() and adj[S].size > 0
        ]
        # A workload with no free contrast coordinates has only the
        # fixed-total direction.  Stationarity on that empty free space is
        # vacuous and is absorbed by the equality multiplier.
        stationarity = max(free_residuals, default=0.0)

    # Documented scales. Primal cell magnitudes grow with the published total,
    # so KKT residuals are reported both in absolute terms and normalized by
    # these scales, matching the solver's relative stopping tolerance.
    scale_z = max(float(np.abs(z[C]).max()) for C in z)
    scale_eta = max(float(np.abs(eta[C]).max()) for C in z)
    primal_scale = 1.0 + scale_z
    dual_scale = 1.0 + scale_eta

    # The complementarity residual z*eta is measured in squared count units,
    # so it is normalized by the product of the primal and dual scales, which
    # gives a dimensionless relative residual consistent with the other five.
    normalized = {
        "total": max_total_error / (1.0 + abs(T)),
        "overlap": max_overlap_error / primal_scale,
        "nonneg": max_nonneg_violation / primal_scale,
        "dual": max_dual_violation / dual_scale,
        "complementarity": complementarity / (primal_scale * dual_scale),
        "stationarity": (None if stationarity is None
                         else stationarity / primal_scale),
    }
    norm_values = [v for v in normalized.values() if v is not None]
    max_normalized = max(norm_values)

    report = {
        "n_tables": len(z),
        "n_cells": int(sum(z[C].size for C in z)),
        "scale_z": scale_z,
        "scale_eta": scale_eta,
        "max_total_error": max_total_error,
        "max_overlap_error": max_overlap_error,
        "max_nonneg_violation": max_nonneg_violation,
        "max_dual_violation": max_dual_violation,
        "complementarity_residual": complementarity,
        "stationarity_residual": stationarity,
        "certificate_type": certificate_type,
        "normalized_residuals": normalized,
        "max_normalized_residual": max_normalized,
        "threshold": threshold,
        "passed": bool(max_normalized <= threshold),
    }
    return report


def print_report(report):
    print("=" * 64)
    print("Matrix-free FT-JMP certificate (solver loop not invoked)")
    print("-" * 64)
    print(f"tables={report['n_tables']}  cells={report['n_cells']}  "
          f"type={report['certificate_type']}")
    print(f"  primal scale max|z|={report['scale_z']:.3e}  "
          f"dual scale max|eta|={report['scale_eta']:.3e}")
    print(f"  per-table total error      : {report['max_total_error']:.3e}")
    print(f"  overlap error              : {report['max_overlap_error']:.3e}")
    print(f"  non-negativity violation   : {report['max_nonneg_violation']:.3e}")
    print(f"  dual feasibility eta >= 0  : {report['max_dual_violation']:.3e}")
    print(f"  complementarity z*eta      : "
          f"{report['complementarity_residual']:.3e}")
    stat = report["stationarity_residual"]
    print("  free-block stationarity    : "
          + ("not tested (direct feasibility)" if stat is None
             else f"{stat:.3e}"))
    print(f"  max normalized residual    : "
          f"{report['max_normalized_residual']:.3e}")
    print(f"  threshold={report['threshold']:.0e}  passed={report['passed']}")
    print("=" * 64)
