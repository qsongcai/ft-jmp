"""Shared CSV schema for process-isolated M6 QP comparison results.

This module intentionally has no solver, data, or transcript imports so that
aggregation can run on a machine without the Loans input or QP dependencies.
"""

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
