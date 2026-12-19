"""Matrix-free production certificate for FT-JMP.

This program never calls the projection solver's optimization loop. Given a
candidate table group z, the non-negativity multipliers eta returned by the
solver, the original IVW transcript q and the published total T, it checks the
KKT conditions directly on the table grids:

  1. per-table totals, by direct summation,
  2. overlap consistency, by marginalizing each table to its shared subsets
     and checking every direct pairwise intersection, including full
     intersections caused by nested released tables,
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

    # 2. overlap consistency through shared lower-dimensional subsets
    reference = {}
    max_overlap_error = 0.0
    for C in z:
        ord_c = solver._ord_C(C)
        for r in range(1, len(ord_c)):
            for subset in combinations(ord_c, r):
                J = frozenset(subset)
                marg = _marginalize(z[C], ord_c, J)
                if J in reference:
                    max_overlap_error = max(
                        max_overlap_error,
                        float(np.abs(marg - reference[J]).max()))
                else:
                    reference[J] = marg

    # The proper-subset sweep does not marginalize a one-attribute table to
    # its full attribute set. A direct intersection check therefore closes
    # the nested-clique case, where a smaller released table is itself the
    # intersection of a pair. For equal-order cliques this repeats an overlap
    # already included above and does not change the residual definition.
    cliques = list(z.keys())
    ord_by_clique = {C: solver._ord_C(C) for C in cliques}
    for i, C in enumerate(cliques):
        ord_c = ord_by_clique[C]
        attrs_c = set(ord_c)
        for C2 in cliques[i + 1:]:
            ord_c2 = ord_by_clique[C2]
            intersection = frozenset(attrs_c.intersection(ord_c2))
            if not intersection:
                continue
            marg_c = _marginalize(z[C], ord_c, intersection)
            marg_c2 = _marginalize(z[C2], ord_c2, intersection)
            max_overlap_error = max(
                max_overlap_error,
                float(np.abs(marg_c - marg_c2).max()))

    # 3. non-negativity and 4. dual feasibility
    max_nonneg_violation = max(float(np.minimum(z[C], 0.0).min()) for C in z)
    max_nonneg_violation = -min(max_nonneg_violation, 0.0)
    max_dual_violation = max(float(np.minimum(eta[C], 0.0).min()) for C in z)
    max_dual_violation = -min(max_dual_violation, 0.0)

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
        stationarity = max(float(np.abs(adj[S]).max())
                           for S in adj if S != frozenset())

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
