"""Compressed equality layouts for the FT-JMP marginal constraints.

The production matrix-free solver does not materialize E.  This standalone
audit compares three explicit sparse representations of the same affine
overlap system:

  1. all pairwise table intersections, matching audit/explicit_model.py;
  2. star/reference marginal equalities for every shared marginal block;
  3. auxiliary shared marginal variables theta_S.

The module also reports dimension-based CSR storage and the analytic equality
rank M-r_F.  Storage numbers describe the constraint matrix only.  They are not
QP factorization memory, solver process peak memory, or FT-JMP memory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from loans_workload import domain as LOANS_DOMAIN  # noqa: E402
from loans_workload import loans_workload  # noqa: E402

RESULT_DIR = HERE / "results"


def product(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


class MarginalIndexer:
    """Flat marginal-state indices for cells of one table."""

    def __init__(self, cols, domain, clique):
        self.cols = list(cols)
        self.domain = dict(domain)
        self.clique = frozenset(clique)
        self.attrs = [a for a in self.cols if a in self.clique]
        self.shape = tuple(self.domain[a] for a in self.attrs)
        self.size = product(self.shape)
        self._cache = {}

    def marginal_ids(self, subset):
        subset = frozenset(subset)
        if subset in self._cache:
            return self._cache[subset]

        subset_attrs = [a for a in self.cols if a in subset]
        coords = np.indices(self.shape, dtype=np.int64).reshape(
            len(self.shape), -1
        )
        strides = {}
        for j, attr in enumerate(subset_attrs):
            strides[attr] = product(
                self.domain[b] for b in subset_attrs[j + 1:]
            )

        ids = np.zeros(self.size, dtype=np.int64)
        for axis, attr in enumerate(self.attrs):
            if attr in strides:
                ids += coords[axis] * strides[attr]

        self._cache[subset] = ids
        return ids


def all_subsets(clique_attrs):
    for order in range(1, len(clique_attrs) + 1):
        for comb in combinations(clique_attrs, order):
            yield frozenset(comb)


class SparseEqualityLayout:
    def __init__(self, name, cols, domain, workload, total, rows, b,
                 columns, slices, nnz):
        self.name = name
        self.cols = list(cols)
        self.domain = dict(domain)
        self.workload = [frozenset(c) for c in workload]
        self.total = float(total)
        self.rows = int(rows)
        self.columns = int(columns)
        self.nnz = int(nnz)
        self.b = np.asarray(b, dtype=np.float64)
        self.slices = dict(slices)
        self.A = None
        self._triplets = None

    def finalize(self, row_chunks, col_chunks, data_chunks):
        rows = np.concatenate(row_chunks).astype(np.int64, copy=False)
        cols = np.concatenate(col_chunks).astype(np.int64, copy=False)
        data = np.concatenate(data_chunks).astype(np.float64, copy=False)
        self.A = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(self.rows, self.columns),
            dtype=np.float64,
        )
        # Explicit canonical sum is unnecessary for the audit solves, but it
        # removes duplicate COO entries before residual multiplication.
        self.A.sum_duplicates()
        self.nnz = int(self.A.nnz)
        return self

    def z_slice(self, clique):
        return self.slices[frozenset(clique)]

    def z_vector(self, tables):
        z = np.zeros(self.columns)
        for clique, table in tables.items():
            sl = self.slices[frozenset(clique)]
            z[sl] = np.asarray(table, dtype=np.float64).reshape(-1)
        return z

    def residual(self, x):
        return float(np.max(np.abs(self.A @ x - self.b)))


def _new_z_layout(name, cols, domain, workload, total):
    workload = [frozenset(c) for c in workload]
    slices = {}
    start = 0
    for clique in workload:
        attrs = [a for a in cols if a in clique]
        size = product(domain[a] for a in attrs)
        slices[clique] = slice(start, start + size)
        start += size
    return start, slices


def build_pairwise(cols, domain, workload, total=100.0):
    """Full pairwise intersection equalities, represented sparsely."""
    workload = [frozenset(c) for c in workload]
    indexers = [MarginalIndexer(cols, domain, c) for c in workload]
    m_cells, slices = _new_z_layout(None, cols, domain, workload, total)

    row_chunks, col_chunks, data_chunks = [], [], []
    b_chunks = []
    row_offset = 0

    for i, indexer in enumerate(indexers):
        n = indexer.size
        local = np.arange(n, dtype=np.int64)
        row_chunks.append(np.full(n, row_offset, dtype=np.int64))
        col_chunks.append(slices[workload[i]].start + local)
        data_chunks.append(np.ones(n))
        b_chunks.append(np.array([total], dtype=np.float64))
        row_offset += 1

    for i in range(len(workload)):
        for j in range(i + 1, len(workload)):
            intersection = workload[i] & workload[j]
            if not intersection:
                continue
            ids_i = indexers[i].marginal_ids(intersection)
            ids_j = indexers[j].marginal_ids(intersection)
            n_shared = int(ids_i.max(initial=-1) + 1)

            local_i = np.arange(indexers[i].size, dtype=np.int64)
            local_j = np.arange(indexers[j].size, dtype=np.int64)

            row_chunks.append(row_offset + ids_i)
            col_chunks.append(slices[workload[i]].start + local_i)
            data_chunks.append(np.ones(indexers[i].size))

            row_chunks.append(row_offset + ids_j)
            col_chunks.append(slices[workload[j]].start + local_j)
            data_chunks.append(-np.ones(indexers[j].size))

            b_chunks.append(np.zeros(n_shared, dtype=np.float64))
            row_offset += n_shared

    layout = SparseEqualityLayout(
        "pairwise", cols, domain, workload, total, row_offset,
        np.concatenate(b_chunks), m_cells, slices, 0,
    )
    return layout.finalize(row_chunks, col_chunks, data_chunks)


def _active_shared_blocks(cols, domain, workload):
    occurrences = defaultdict(list)
    indexers = []
    for i, clique in enumerate(workload):
        indexer = MarginalIndexer(cols, domain, clique)
        indexers.append(indexer)
        for block in all_subsets(indexer.attrs):
            occurrences[block].append(i)
    active = {
        block: tuple(ids)
        for block, ids in occurrences.items()
        if len(ids) >= 2
    }
    ordered = sorted(active.items(), key=lambda item: (len(item[0]), sorted(item[0])))
    return indexers, ordered


def build_star(cols, domain, workload, total=100.0):
    """Reference-marginal star constraints for every shared block."""
    workload = [frozenset(c) for c in workload]
    indexers, blocks = _active_shared_blocks(cols, domain, workload)
    m_cells, slices = _new_z_layout(None, cols, domain, workload, total)

    row_chunks, col_chunks, data_chunks = [], [], []
    b_chunks = []
    row_offset = 0

    for i, indexer in enumerate(indexers):
        n = indexer.size
        local = np.arange(n, dtype=np.int64)
        row_chunks.append(np.full(n, row_offset, dtype=np.int64))
        col_chunks.append(slices[workload[i]].start + local)
        data_chunks.append(np.ones(n))
        b_chunks.append(np.array([total], dtype=np.float64))
        row_offset += 1

    for block, occurrence in blocks:
        block_size = product(domain[a] for a in block)
        sizes = [indexers[i].size for i in occurrence]
        reference = occurrence[int(np.argmin(sizes))]
        ref_ids = indexers[reference].marginal_ids(block)
        ref_start = slices[workload[reference]].start

        for i in occurrence:
            if i == reference:
                continue
            ids = indexers[i].marginal_ids(block)
            n_i = indexers[i].size
            local_i = np.arange(n_i, dtype=np.int64)
            local_ref = np.arange(indexers[reference].size, dtype=np.int64)

            row_chunks.append(row_offset + ids)
            col_chunks.append(slices[workload[i]].start + local_i)
            data_chunks.append(np.ones(n_i))

            row_chunks.append(row_offset + ref_ids)
            col_chunks.append(ref_start + local_ref)
            data_chunks.append(-np.ones(indexers[reference].size))

            b_chunks.append(np.zeros(block_size, dtype=np.float64))
            row_offset += block_size

    layout = SparseEqualityLayout(
        "star", cols, domain, workload, total, row_offset,
        np.concatenate(b_chunks), m_cells, slices, 0,
    )
    return layout.finalize(row_chunks, col_chunks, data_chunks)


def build_auxiliary(cols, domain, workload, total=100.0):
    """Shared auxiliary marginal theta_S equality layout."""
    workload = [frozenset(c) for c in workload]
    indexers, blocks = _active_shared_blocks(cols, domain, workload)
    m_cells, slices = _new_z_layout(None, cols, domain, workload, total)

    theta_offsets = {}
    theta_total = 0
    for block, _ in blocks:
        theta_offsets[block] = m_cells + theta_total
        theta_total += product(domain[a] for a in block)

    row_chunks, col_chunks, data_chunks = [], [], []
    b_chunks = []
    row_offset = 0

    for i, indexer in enumerate(indexers):
        n = indexer.size
        local = np.arange(n, dtype=np.int64)
        row_chunks.append(np.full(n, row_offset, dtype=np.int64))
        col_chunks.append(slices[workload[i]].start + local)
        data_chunks.append(np.ones(n))
        b_chunks.append(np.array([total], dtype=np.float64))
        row_offset += 1

    for block, occurrence in blocks:
        block_size = product(domain[a] for a in block)
        theta_start = theta_offsets[block]

        for i in occurrence:
            ids = indexers[i].marginal_ids(block)
            n_i = indexers[i].size
            local_i = np.arange(n_i, dtype=np.int64)
            block_local = np.arange(block_size, dtype=np.int64)

            row_chunks.append(row_offset + ids)
            col_chunks.append(slices[workload[i]].start + local_i)
            data_chunks.append(np.ones(n_i))

            row_chunks.append(row_offset + block_local)
            col_chunks.append(theta_start + block_local)
            data_chunks.append(-np.ones(block_size))

            b_chunks.append(np.zeros(block_size, dtype=np.float64))
            row_offset += block_size

    layout = SparseEqualityLayout(
        "auxiliary", cols, domain, workload, total, row_offset,
        np.concatenate(b_chunks), m_cells + theta_total, slices, 0,
    )
    layout.theta_offsets = dict(theta_offsets)
    layout.theta_columns = theta_total
    return layout.finalize(row_chunks, col_chunks, data_chunks)


def analytic_counts(cols, domain, workload):
    """Rows, columns, nnz, CSR bytes, and rank for all three layouts."""
    workload = [frozenset(c) for c in workload]
    attrs = {
        C: [a for a in cols if a in C] for C in workload
    }
    sizes = {
        C: product(domain[a] for a in attrs[C]) for C in workload
    }
    m_cells = sum(sizes.values())

    # Full pairwise intersections.
    pair_rows = len(workload)
    pair_nnz = m_cells
    for i in range(len(workload)):
        for j in range(i + 1, len(workload)):
            intersection = workload[i] & workload[j]
            if intersection:
                n_shared = product(domain[a] for a in intersection)
                pair_rows += n_shared
                pair_nnz += sizes[workload[i]] + sizes[workload[j]]

    # Shared marginal closure.
    occurrences = defaultdict(list)
    for i, C in enumerate(workload):
        for block in all_subsets(attrs[C]):
            occurrences[block].append(i)

    active = {S: tuple(ids) for S, ids in occurrences.items() if len(ids) >= 2}

    star_rows = len(workload)
    star_nnz = m_cells
    aux_rows = len(workload)
    aux_nnz = m_cells
    theta_columns = 0

    for block, ids in active.items():
        n_s = product(domain[a] for a in block)
        block_sizes = [sizes[workload[i]] for i in ids]
        reference_pos = int(np.argmin(block_sizes))
        n_ref = block_sizes[reference_pos]

        star_rows += (len(ids) - 1) * n_s
        star_nnz += sum(block_sizes) + (len(ids) - 2) * n_ref

        aux_rows += len(ids) * n_s
        aux_nnz += sum(block_sizes) + len(ids) * n_s
        theta_columns += n_s

    # Free Helmert coefficient dimension and exact equality rank.
    downclosure = set()
    free_dimension = 0
    for C in workload:
        for block in all_subsets(attrs[C]):
            if block not in downclosure:
                downclosure.add(block)
                free_dimension += product(domain[a] - 1 for a in block)

    rank = m_cells - free_dimension

    def csr_gib(nnz, rows):
        return (12 * nnz + 4 * (rows + 1)) / (2 ** 30)

    return {
        "cells": m_cells,
        "free_dimension": free_dimension,
        "rank": rank,
        "layouts": {
            "pairwise": {
                "rows": pair_rows,
                "columns": m_cells,
                "nnz": pair_nnz,
                "csr_gib": csr_gib(pair_nnz, pair_rows),
            },
            "star": {
                "rows": star_rows,
                "columns": m_cells,
                "nnz": star_nnz,
                "csr_gib": csr_gib(star_nnz, star_rows),
            },
            "auxiliary": {
                "rows": aux_rows,
                "columns": m_cells + theta_columns,
                "z_columns": m_cells,
                "theta_columns": theta_columns,
                "nnz": aux_nnz,
                "csr_gib": csr_gib(aux_nnz, aux_rows),
            },
        },
    }


def solve_clarabel(layout, q, tolerance=1e-10):
    import cvxpy as cp

    x = cp.Variable(layout.columns)
    z = x[:q.size]
    constraints = [
        layout.A @ x == layout.b,
        z >= 0,
    ]
    objective = cp.Minimize(0.5 * cp.sum_squares(z - q))
    problem = cp.Problem(objective, constraints)

    wall_start = time.perf_counter()
    problem.solve(
        solver=cp.CLARABEL,
        tol_gap_abs=tolerance,
        tol_gap_rel=tolerance,
        tol_feas=tolerance,
        max_iter=200000,
        verbose=False,
    )
    wall_time = time.perf_counter() - wall_start

    if x.value is None:
        raise RuntimeError(f"{layout.name} solve failed: {problem.status}")

    solution = np.asarray(x.value, dtype=np.float64)
    z_value = solution[:q.size]
    own_residual = layout.residual(solution)
    nonneg_violation = float(max(0.0, -np.min(z_value)))
    return {
        "status": problem.status,
        "objective": float(problem.value),
        "wall_time_s": wall_time,
        "solver_time_s": (
            None if problem.solver_stats.solve_time is None
            else float(problem.solver_stats.solve_time)
        ),
        "num_iters": problem.solver_stats.num_iters,
        "equality_residual": own_residual,
        "nonneg_violation": nonneg_violation,
        "z": z_value,
    }


def random_consistent_q(cols, domain, workload, total, seed, noise_scale=0.08):
    rng = np.random.default_rng(seed)
    tables = {}
    for clique in workload:
        attrs = [a for a in cols if a in clique]
        shape = tuple(domain[a] for a in attrs)
        n_cells = product(shape)
        base = np.full(n_cells, total / n_cells, dtype=np.float64)
        tables[clique] = base + rng.normal(
            0.0, noise_scale * total / n_cells, size=n_cells
        )
    return tables


def qp_equivalence_case(name, cols, domain, workload, total=100.0, seed=1001):
    workload = [frozenset(c) for c in workload]
    q_tables = random_consistent_q(cols, domain, workload, total, seed)

    builders = {
        "pairwise": build_pairwise,
        "star": build_star,
        "auxiliary": build_auxiliary,
    }
    layouts = {}
    results = {}
    solutions = {}
    q_vector = None

    for layout_name, builder in builders.items():
        build_start = time.perf_counter()
        layout = builder(cols, domain, workload, total)
        build_time = time.perf_counter() - build_start
        if q_vector is None:
            q_vector = layout.z_vector(q_tables)
        solved = solve_clarabel(layout, q_vector)
        solutions[layout_name] = solved.pop("z")
        layouts[layout_name] = layout
        results[layout_name] = {
            "build_time_s": build_time,
            "rows": layout.rows,
            "columns": layout.columns,
            "nnz": layout.nnz,
            **solved,
        }

    z_full = solutions["pairwise"]
    output = {"name": name, "total": total, "seed": seed, "methods": {}}
    for layout_name in ("pairwise", "star", "auxiliary"):
        z_value = solutions[layout_name]
        semantic_residual = float(
            np.max(np.abs(layouts["pairwise"].A @ z_value - layouts["pairwise"].b))
        )
        output["methods"][layout_name] = {
            **results[layout_name],
            "max_abs_z_diff_vs_pairwise": float(
                np.max(np.abs(z_value - z_full))
            ),
            "objective_diff_vs_pairwise": float(
                abs(
                    results[layout_name]["objective"]
                    - results["pairwise"]["objective"]
                )
            ),
            "pairwise_constraint_residual": semantic_residual,
        }

    max_z_diff = max(
        output["methods"][name_]["max_abs_z_diff_vs_pairwise"]
        for name_ in ("star", "auxiliary")
    )
    max_semantic = max(
        output["methods"][name_]["pairwise_constraint_residual"]
        for name_ in ("star", "auxiliary")
    )
    output["max_compressed_z_diff"] = max_z_diff
    output["max_compressed_pairwise_residual"] = max_semantic
    output["passed"] = bool(max_z_diff < 1e-5 and max_semantic < 1e-6)
    return output


def synthetic_cases():
    return [
        (
            "equal_overlap",
            ["A", "B", "C"],
            {"A": 2, "B": 3, "C": 2},
            [["A", "B"], ["A", "C"], ["B", "C"]],
        ),
        (
            "unequal_nested",
            ["A", "B", "C", "D"],
            {"A": 2, "B": 3, "C": 2, "D": 2},
            [["A", "B", "C"], ["A", "B"], ["A", "D"]],
        ),
        (
            "disconnected",
            ["A", "B", "C", "D"],
            {"A": 2, "B": 2, "C": 3, "D": 2},
            [["A", "B"], ["C", "D"]],
        ),
        (
            "mixed_order_cycle",
            ["A", "B", "C", "D"],
            {"A": 2, "B": 3, "C": 2, "D": 3},
            [["A", "B", "C"], ["B", "D"], ["C", "D"], ["A", "D"]],
        ),
        (
            "nested_chain",
            ["A", "B", "C", "D"],
            {"A": 3, "B": 2, "C": 2, "D": 2},
            [["A", "B", "C"], ["A", "B"], ["A"]],
        ),
    ]


def write_count_table(rows):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "compressed_constraint_layout.csv"
    fields = [
        "K", "cells", "free_dimension", "rank", "redundant_pairwise_rows",
        "layout", "rows", "columns", "theta_columns", "nnz", "csr_gib",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def write_qp_summary(qp_results):
    path = RESULT_DIR / "compressed_constraint_qp_summary.csv"
    fields = [
        "case", "method", "status", "rows", "columns", "nnz",
        "build_time_s", "solver_time_s", "wall_time_s", "objective",
        "equality_residual", "nonneg_violation",
        "max_z_diff_vs_pairwise", "objective_diff_vs_pairwise",
        "pairwise_constraint_residual",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group in ("synthetic", "loans"):
            for case in qp_results[group]:
                for method, values in case["methods"].items():
                    writer.writerow({
                        "case": case["name"],
                        "method": method,
                        **{key: values.get(key) for key in fields[3:]},
                    })
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count-sizes", type=int, nargs="*",
                        default=[64, 128, 256, 512, 1024])
    parser.add_argument("--qp-sizes", type=int, nargs="*", default=[64, 128])
    parser.add_argument("--no-synthetic", action="store_true")
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    cols = sorted(LOANS_DOMAIN)

    count_rows = []
    count_json = {}
    for k in args.count_sizes:
        workload = loans_workload(k)
        counts = analytic_counts(cols, LOANS_DOMAIN, workload)
        count_json[str(k)] = counts
        redundant = counts["layouts"]["pairwise"]["rows"] - counts["rank"]
        for layout_name, values in counts["layouts"].items():
            count_rows.append({
                "K": k,
                "cells": counts["cells"],
                "free_dimension": counts["free_dimension"],
                "rank": counts["rank"],
                "redundant_pairwise_rows": redundant,
                "layout": layout_name,
                "rows": values["rows"],
                "columns": values["columns"],
                "theta_columns": values.get("theta_columns", 0),
                "nnz": values["nnz"],
                "csr_gib": values["csr_gib"],
            })
        print(
            f"K={k}: M={counts['cells']} rank={counts['rank']} "
            f"pair={counts['layouts']['pairwise']['rows']}/"
            f"{counts['layouts']['pairwise']['nnz']} "
            f"star={counts['layouts']['star']['rows']}/"
            f"{counts['layouts']['star']['nnz']} "
            f"aux={counts['layouts']['auxiliary']['rows']}/"
            f"{counts['layouts']['auxiliary']['nnz']}"
        )

    csv_path = write_count_table(count_rows)

    qp_results = {"synthetic": [], "loans": []}
    if not args.no_synthetic:
        for name, syn_cols, domain, workload in synthetic_cases():
            result = qp_equivalence_case(
                name, syn_cols, domain, [frozenset(x) for x in workload]
            )
            qp_results["synthetic"].append(result)
            print(
                f"[synthetic:{name}] passed={result['passed']} "
                f"maxdz={result['max_compressed_z_diff']:.2e} "
                f"semantic={result['max_compressed_pairwise_residual']:.2e}"
            )

    for k in args.qp_sizes:
        workload = loans_workload(k)
        result = qp_equivalence_case(
            f"loans_K{k}", cols, LOANS_DOMAIN, workload, seed=1001
        )
        qp_results["loans"].append(result)
        print(
            f"[loans:K{k}] passed={result['passed']} "
            f"maxdz={result['max_compressed_z_diff']:.2e} "
            f"semantic={result['max_compressed_pairwise_residual']:.2e}"
        )

    qp_csv_path = write_qp_summary(qp_results)
    json_path = RESULT_DIR / "compressed_constraint_qp.json"
    with json_path.open("w") as handle:
        json.dump({"counts": count_json, "qp": qp_results}, handle, indent=2)

    print(f"Wrote {csv_path}")
    print(f"Wrote {qp_csv_path}")
    print(f"Wrote {json_path}")

    all_passed = all(
        case["passed"]
        for case in qp_results["synthetic"] + qp_results["loans"]
    )
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
