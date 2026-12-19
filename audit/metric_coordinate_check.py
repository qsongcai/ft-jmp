#!/usr/bin/env python3
"""Coordinate check for FT-JMP and GReM residual quadratic weights.

This script is deterministic and uses only small explicit matrices. It checks:
1. the successive-difference and orthonormal Helmert coordinates span the same
   zero-sum subspace;
2. a GReM residual quadratic form becomes an isotropic canonical-contrast form;
3. FT-JMP block weights equal the Gram scalar of its table embedding;
4. proportionality under equal-variance direct marginal sources and failure of
   proportionality in a heteroscedastic counterexample.

The GReM-LNN 2**|S| prescription is reported separately. It is not conflated with
the covariance formula for an isotropic Gaussian marginal measurement.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP

RESULTS = ROOT / "audit" / "results"


def helmert(n: int) -> np.ndarray:
    """Orthonormal zero-sum basis, matching ftjmp.solver.FTJMP."""
    raw = np.zeros((n, n - 1))
    for k in range(n - 1):
        raw[: k + 1, k] = 1.0
        raw[k + 1, k] = -(k + 1.0)
    q, _ = np.linalg.qr(raw)
    return q


def difference_matrix(n: int) -> np.ndarray:
    return np.eye(n - 1, n) - np.eye(n - 1, n, k=1)


def embedding_matrix(domain: dict[str, int], table: frozenset[str],
                     block: frozenset[str]) -> np.ndarray:
    """Kronecker embedding P_{C,S}; omitted table axes use 1/n * ones."""
    mat = np.ones((1, 1))
    for a in table:
        n_a = domain[a]
        if a in block:
            local = helmert(n_a)
        else:
            local = np.ones((n_a, 1)) / n_a
        mat = np.kron(mat, local)
    return mat


def residual_transform(domain: dict[str, int], block: frozenset[str]):
    """Return Q_S, D_S, and B_S = D_S Q_S for attributes in S."""
    q = np.ones((1, 1))
    d = np.ones((1, 1))
    for a in block:
        n_a = domain[a]
        q = np.kron(q, helmert(n_a))
        d = np.kron(d, difference_matrix(n_a))
    b = d @ q
    return q, d, b


def grem_precision(domain: dict[str, int], block: frozenset[str],
                   sources: list[tuple[frozenset[str], float]]) -> float:
    """Canonical precision from marginal-derived residual measurements.

    Each source is (gamma, sigma_gamma), with covariance
    sigma_gamma^2 * prod_{a in gamma\\S} n_a * D_S D_S^T.
    """
    total = 0.0
    for gamma, sigma in sources:
        if block <= gamma:
            scale = sigma * sigma
            for a in gamma - block:
                scale *= domain[a]
            total += 1.0 / scale
    return total


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261219)

    domain = {"1": 2, "2": 2}
    workload = [frozenset({"1", "2"}), frozenset({"1"})]
    blocks = [frozenset({"1"}), frozenset({"2"})]

    checks: dict[str, float | bool | str] = {}
    rows: list[dict[str, object]] = []

    # 1. Coordinate transform and quadratic-form identity.
    transform_errors = []
    objective_errors = []
    for s in blocks:
        q, d, b = residual_transform(domain, s)
        transform_errors.append(float(np.linalg.norm(d - b @ q.T)))

        x = rng.normal(size=(q.shape[1], 1))
        z = rng.normal(size=(d.shape[0], 1))
        alpha = b @ x
        c = 2.0 ** len(s)
        k = c * (d @ d.T)

        original = float(((alpha - z).T @ np.linalg.solve(k, alpha - z)).item())
        x_hat = np.linalg.solve(b, z)
        canonical = float(((1.0 / c) * (x - x_hat).T @ (x - x_hat)).item())
        objective_errors.append(abs(original - canonical))

        # One stated GReM-LNN block term, K = 2^|S| D D^T, becomes 2^-|S| I.
        _, d_s, b_s = residual_transform(domain, s)
        k_lnn = (2.0 ** len(s)) * (d_s @ d_s.T)
        canonical_hessian = b_s.T @ np.linalg.solve(k_lnn, b_s)
        expected = (2.0 ** (-len(s))) * np.eye(q.shape[1])
        rows.append({
            "scenario": "lnn_single_term",
            "block": "".join(sorted(s)),
            "ft_w": "",
            "grem_precision": float(2.0 ** (-len(s))),
            "ratio_grem_over_ft": "",
            "canonical_hessian_error": float(
                np.linalg.norm(canonical_hessian - expected)
            ),
        })

    checks["coordinate_reconstruction_max_error"] = max(transform_errors)
    checks["quadratic_identity_max_abs_error"] = max(objective_errors)

    # 2. FT-JMP embedding Gram weights, independently from solver.py.
    ft_w: dict[frozenset[str], float] = {}
    gram_errors = []
    for s in blocks:
        w = 0.0
        for c in workload:
            if s <= c:
                p = embedding_matrix(domain, c, s)
                gram = p.T @ p
                expected_scalar = 1.0
                for a in c - s:
                    expected_scalar /= domain[a]
                gram_errors.append(
                    float(np.linalg.norm(gram - expected_scalar * np.eye(p.shape[1])))
                )
                w += expected_scalar
        ft_w[s] = w
    checks["ft_embedding_gram_max_error"] = max(gram_errors)

    solver = FTJMP(list(domain), domain, workload)
    solver_weight_errors = []
    for s in blocks:
        solver_weight_errors.append(abs(float(solver.w[s]) - ft_w[s]))
    checks["ft_solver_weight_max_error"] = max(solver_weight_errors)

    cross_errors = []
    c12 = frozenset({"1", "2"})
    p1 = embedding_matrix(domain, c12, blocks[0])
    p2 = embedding_matrix(domain, c12, blocks[1])
    cross_errors.append(float(np.linalg.norm(p1.T @ p2)))
    checks["ft_cross_block_gram_max_error"] = max(cross_errors)

    # 3. Equal-variance direct marginal sources: p_S = w_S / sigma^2.
    equal_sources = [(c, 1.0) for c in workload]
    equal_ratios = {}
    for s in blocks:
        p = grem_precision(domain, s, equal_sources)
        ratio = p / ft_w[s]
        equal_ratios[s] = ratio
        rows.append({
            "scenario": "equal_sigma_direct_marginals",
            "block": "".join(sorted(s)),
            "ft_w": ft_w[s],
            "grem_precision": p,
            "ratio_grem_over_ft": ratio,
            "canonical_hessian_error": "",
        })
    equal_ratio_values = list(equal_ratios.values())
    checks["equal_sigma_max_ratio_spread"] = float(
        max(equal_ratio_values) - min(equal_ratio_values)
    )

    # 4. Heteroscedastic counterexample.
    hetero_sources = [
        (frozenset({"1", "2"}), 2.0),
        (frozenset({"1"}), 1.0),
    ]
    hetero_ratios = {}
    for s in blocks:
        p = grem_precision(domain, s, hetero_sources)
        ratio = p / ft_w[s]
        hetero_ratios[s] = ratio
        rows.append({
            "scenario": "heteroscedastic_sigma12_2_sigma1_1",
            "block": "".join(sorted(s)),
            "ft_w": ft_w[s],
            "grem_precision": p,
            "ratio_grem_over_ft": ratio,
            "canonical_hessian_error": "",
        })
    hetero_ratio_values = list(hetero_ratios.values())
    checks["heteroscedastic_ratio_min"] = min(hetero_ratio_values)
    checks["heteroscedastic_ratio_max"] = max(hetero_ratio_values)
    checks["heteroscedastic_ratio_spread"] = float(
        max(hetero_ratio_values) - min(hetero_ratio_values)
    )
    checks["heteroscedastic_not_global_proportional"] = bool(
        max(hetero_ratio_values) / min(hetero_ratio_values) > 1.0 + 1e-12
    )

    # Exact decimal values for the manuscript's binary counterexample.
    exact = {
        "W": ["12", "1"],
        "n": {"1": 2, "2": 2},
        "w_1": 3.0 / 2.0,
        "w_2": 1.0 / 2.0,
        "hetero_sigma_12": 2.0,
        "hetero_sigma_1": 1.0,
        "p_1": 1.0 / 8.0 + 1.0,
        "p_2": 1.0 / 8.0,
        "ratio_1": (9.0 / 8.0) / (3.0 / 2.0),
        "ratio_2": (1.0 / 8.0) / (1.0 / 2.0),
    }

    payload = {
        "domain": domain,
        "workload": ["12", "1"],
        "checks": checks,
        "exact_counterexample": exact,
        "rows": rows,
        "scope": (
            "Equal-variance result assumes one direct marginal source for each "
            "target table and no IVW fusion, repeated measurements, missing "
            "residual regularization, or additional penalties. The LNN rows "
            "use the stated K=2^|S| D D^T block formula and do not assert that "
            "this is the same noise covariance as Theorem 2 of the GReM paper."
        ),
    }

    json_path = RESULTS / "metric_coordinate_check.json"
    csv_path = RESULTS / "metric_coordinate_check.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    fieldnames = [
        "scenario", "block", "ft_w", "grem_precision",
        "ratio_grem_over_ft", "canonical_hessian_error",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({
        "json": str(json_path),
        "csv": str(csv_path),
        "checks": checks,
        "exact": exact,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
