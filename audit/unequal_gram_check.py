"""Explicit check of the block Gram identity on an unequal-size workload.

Reviewer request (round 3, major point 1): write down A_{C,S} entry by entry on
a small workload whose tables have different domains, verify that A^T A is the
block diagonal diag_S(w_S I), verify that marginalizing table C onto J keeps
exactly the blocks with S subset of J and maps them onto the same shared
coordinates, and compare the matrix-free solution with an explicit sparse QP.

The matrix A is assembled cell by cell: rows are the stacked cells of every
released table, columns are the shared block coordinates, so entry
((C,c),(S,j)) equals prod_{a in S} Q_a[c_a, j_a] times prod_{a in C\\S} 1/n_a.
Nothing here reuses the matrix-free transform.
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/..")
from ftjmp.solver import FTJMP, helmert  # noqa: E402

COLS = ["a", "b", "c"]
DOMAIN = {"a": 2, "b": 3, "c": 4}
WORKLOAD = [frozenset("ab"), frozenset("bc"), frozenset("abc")]


def ord_of(S):
    return [a for a in COLS if a in S]


def block_list():
    blocks = [frozenset()]
    for k in (1, 2, 3):
        for comb in itertools.combinations(COLS, k):
            S = frozenset(comb)
            if any(S <= C for C in WORKLOAD):
                blocks.append(S)
    return blocks


def block_dims(S):
    return tuple(DOMAIN[a] - 1 for a in ord_of(S))


def assemble(blocks):
    """Return A (rows = stacked table cells, cols = shared block coordinates)."""
    col_of = {}
    start = 0
    for S in blocks:
        for idx in itertools.product(*[range(d) for d in block_dims(S)]):
            col_of[(S, idx)] = start
            start += 1
    rows, table_rows = [], {}
    for C in WORKLOAD:
        oc = ord_of(C)
        cells = list(itertools.product(*[range(DOMAIN[a]) for a in oc]))
        table_rows[C] = (len(rows), len(rows) + len(cells))
        rows.extend([(C, oc, cell) for cell in cells])
    A = np.zeros((len(rows), start))
    for r, (C, oc, cell) in enumerate(rows):
        for S in blocks:
            if not S <= C:
                continue
            js = [cell[oc.index(a)] for a in ord_of(S)]
            for idx in itertools.product(*[range(d) for d in block_dims(S)]):
                val = 1.0
                for a, j in zip(ord_of(S), idx):
                    val *= helmert(DOMAIN[a])[js[ord_of(S).index(a)], j]
                for a in oc:
                    if a not in S:
                        val *= 1.0 / DOMAIN[a]
                A[r, col_of[(S, idx)]] = val
    return A, col_of, table_rows


def main():
    out = {}
    blocks = block_list()
    A, col_of, table_rows = assemble(blocks)
    G = A.T @ A

    w = {S: sum(np.prod([1.0 / DOMAIN[a] for a in C if a not in S])
                for C in WORKLOAD if S <= C) for S in blocks}

    worst, off = 0.0, 0.0
    for S in blocks:
        n = int(np.prod(block_dims(S)))
        i0 = col_of[(S, tuple(0 for _ in block_dims(S)))]
        blk = G[i0:i0 + n, i0:i0 + n]
        worst = max(worst, float(np.abs(blk - w[S] * np.eye(n)).max()))
        for U in blocks:
            if U == S:
                continue
            m = int(np.prod(block_dims(U)))
            j0 = col_of[(U, tuple(0 for _ in block_dims(U)))]
            off = max(off, float(np.abs(G[i0:i0 + n, j0:j0 + m]).max()))
    out["gram_diag_max_error"] = worst
    out["gram_offdiag_max_abs"] = off
    out["n_blocks"] = len(blocks)
    out["n_columns"] = int(A.shape[1])
    out["n_rows"] = int(A.shape[0])
    out["block_weights"] = {"".join(sorted(S)) or "empty": float(w[S]) for S in blocks}

    # marginalization: sum table abc onto ab, blocks S subset of ab must survive
    J = frozenset("ab")
    r0, r1 = table_rows[frozenset("abc")]
    oa = ord_of(frozenset("abc"))
    keep_axes = tuple(i for i, a in enumerate(oa) if a not in J)
    marg = A[r0:r1].reshape(tuple(DOMAIN[a] for a in oa) + (A.shape[1],)).sum(axis=keep_axes)
    marg = marg.reshape(-1, A.shape[1])
    rj0, rj1 = table_rows[J]
    marg_err, killed = 0.0, 0.0
    marg_rows = list(itertools.product(*[range(DOMAIN[a]) for a in ord_of(J)]))
    for S in blocks:
        if S <= J:
            dims = [DOMAIN[a] - 1 for a in ord_of(S)]
            for r, cell in enumerate(marg_rows):
                js = tuple(cell[ord_of(J).index(a)] for a in ord_of(S))
                if any(v >= d for v, d in zip(js, dims)):
                    continue
                j = col_of[(S, js)]
                colj = A[rj0 + r, j]
                marg_err = max(marg_err, float(np.abs(marg[r, j] - colj)))
        else:
            for idx in itertools.product(*[range(d) for d in block_dims(S)]):
                j = col_of[(S, idx)]
                killed = max(killed, float(np.abs(marg[:, j]).max()))
    out["marginalization_max_error"] = marg_err
    out["vanishing_block_max_abs"] = killed

    # explicit sparse QP versus the matrix-free solver
    import cvxpy as cp

    rng = np.random.default_rng(7)
    n_tables = {C: int(np.prod([DOMAIN[a] for a in ord_of(C)])) for C in WORKLOAD}
    T = 400.0
    x0 = np.zeros(A.shape[1])
    for k, S in enumerate(blocks):
        n = int(np.prod(block_dims(S)))
        i0 = col_of[(S, tuple(0 for _ in block_dims(S)))]
        x0[i0:i0 + n] = rng.random(n)
    i0 = col_of[(frozenset(), ())]
    x0[i0] = T
    solver = FTJMP(COLS, DOMAIN, WORKLOAD)
    y0 = A @ x0
    qv = y0.copy()
    for C in WORKLOAD:
        a0, a1 = table_rows[C]
        scale = 0.9 * float(np.mean(y0[a0:a1]))
        qv[a0:a1] = y0[a0:a1] + scale * rng.standard_normal(a1 - a0)
    q = {}
    for C in WORKLOAD:
        a0, a1 = table_rows[C]
        q[C] = qv[a0:a1].reshape(tuple(DOMAIN[a] for a in ord_of(C)))

    z_free, iters = solver.solve(q, T, rel=1e-12)
    z_ft = np.concatenate([z_free[C].reshape(-1) for C in WORKLOAD])

    xvar = cp.Variable(A.shape[1])
    Az = A @ xvar
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Az - qv)),
                      [Az >= 0, xvar[i0] == T])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
    z_qp = A @ xvar.value
    out["qp_status"] = prob.status
    out["qp_vs_matrixfree_max_abs"] = float(np.abs(z_qp - z_ft).max())
    out["obj_matrixfree"] = float(0.5 * np.sum((z_ft - qv) ** 2))
    out["obj_qp"] = float(prob.value)
    out["iters_matrixfree"] = int(iters)
    out["min_z_matrixfree"] = float(z_ft.min())
    out["min_z_qp"] = float(z_qp.min())
    out["consistency_residual_matrixfree"] = float(
        np.abs(z_ft - A @ np.linalg.lstsq(A, z_ft, rcond=None)[0]).max())
    out["consistency_residual_qp"] = float(
        np.abs(z_qp - A @ np.linalg.lstsq(A, z_qp, rcond=None)[0]).max())
    out["table_sizes"] = {"".join(ord_of(C)): n_tables[C] for C in WORKLOAD}
    out["cells_total"] = int(sum(n_tables.values()))
    out["T"] = T
    print(json.dumps(out, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results/unequal_gram_check.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
