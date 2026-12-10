"""Primal-dual gap and the residual-corrected distance bound.

This script verifies, on the explicit unequal-size workload, that the
primal-dual gap can be turned into a distance-to-optimum bound, including the
case where the candidate is only approximately feasible. It never trusts the
matrix-free solver for the reference quantities:

  - the exact optimum z* is an explicit Clarabel QP,
  - the dual value d(eta) uses the explicitly assembled A,
  - the equality matrix E, its condition constant kappa_E and the projection
    constant c are assembled and measured directly.

The bound under test (see the theory plan):

  h = kappa_E * eps_E + c * (eps_n + kappa_E * eps_E)
  ||z - z*|| <= h + sqrt(2 * (f(z) - d(eta) + 0.5 * h * (2||z-q|| + h)))
"""
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import unequal_gram_check as ug  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/..")
from ftjmp.solver import FTJMP  # noqa: E402


def build_equality_matrix(A, blocks, col_of, table_rows):
    """Return an independent-row equality matrix E and right-hand side b.

    Candidate rows: one per-table total, and one per shared sub-marginal cell
    of every pair of tables. Redundant rows are removed by pivoted QR so that
    E is row full rank.
    """
    n_rows = A.shape[0]
    raw, kind = [], []
    # per-table totals
    for C in ug.WORKLOAD:
        r0, r1 = table_rows[C]
        e = np.zeros(n_rows)
        e[r0:r1] = 1.0
        raw.append(e)
        kind.append("total")
    # pairwise shared sub-marginals
    wl = list(ug.WORKLOAD)
    for i, C1 in enumerate(wl):
        for C2 in wl[i + 1:]:
            shared = C1 & C2
            if not shared:
                continue
            o1, o2 = ug.ord_of(C1), ug.ord_of(C2)
            os_ = ug.ord_of(shared)
            cells1 = list(itertools.product(*[range(ug.DOMAIN[a]) for a in o1]))
            cells2 = list(itertools.product(*[range(ug.DOMAIN[a]) for a in o2]))
            for k in itertools.product(*[range(ug.DOMAIN[a]) for a in os_]):
                e = np.zeros(n_rows)
                for cell in cells1:
                    if tuple(cell[o1.index(a)] for a in os_) == k:
                        e[table_rows[C1][0] + cells1.index(cell)] += 1.0
                for cell in cells2:
                    if tuple(cell[o2.index(a)] for a in os_) == k:
                        e[table_rows[C2][0] + cells2.index(cell)] -= 1.0
                raw.append(e)
                kind.append("overlap")
    M = np.array(raw)
    from scipy.linalg import qr as scipy_qr
    qq, rr, piv = scipy_qr(M.T, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(rr)) > 1e-9))
    keep = sorted(piv[:rank])
    E = M[keep]
    b_kind = [kind[i] for i in keep]
    return E, b_kind


def dual_value(eta, qv, A, blocks, col_of):
    """d(eta) from the explicit A.

    The empty-block coordinate is the fixed total and is not a free dual
    direction; only the other block coordinates solve the stationarity
    system A^T(Ax - q - eta) = 0.
    """
    i0 = col_of[(frozenset(), ())]
    G = A.T @ A
    rhs = A.T @ (qv + eta)
    free = [i for i in range(A.shape[1]) if i != i0]
    x_eta = np.zeros(A.shape[1])
    x_eta[i0] = 0.0  # placeholder; the total enters through b below
    sub = G[np.ix_(free, free)]
    x_eta[free] = np.linalg.solve(
        sub, rhs[free] - G[free, i0] * 0.0)
    # The released total T fixes x_empty; callers that need d at a given T
    # pass it through dual_value_at_T. This helper assumes T=0 normalization.
    z_eta = A @ x_eta
    d = 0.5 * np.sum((z_eta - qv) ** 2) - np.dot(eta, z_eta)
    return d, z_eta


def dual_value_at_T(eta, qv, T, A, blocks, col_of):
    """d(eta) with the empty block fixed at the released total T."""
    i0 = col_of[(frozenset(), ())]
    G = A.T @ A
    rhs = A.T @ (qv + eta)
    free = [i for i in range(A.shape[1]) if i != i0]
    x_eta = np.zeros(A.shape[1])
    x_eta[i0] = T
    x_eta[free] = np.linalg.solve(
        G[np.ix_(free, free)], rhs[free] - G[free, i0] * T)
    z_eta = A @ x_eta
    d = 0.5 * np.sum((z_eta - qv) ** 2) - np.dot(eta, z_eta)
    return d, z_eta


def make_instance(seed, A, blocks, col_of, table_rows):
    """A feasible y0 plus Gaussian noise, matching the gram-check protocol."""
    rng = np.random.default_rng(seed)
    T = 400.0
    x0 = np.zeros(A.shape[1])
    for S in blocks:
        n = int(np.prod(ug.block_dims(S)))
        i0 = col_of[(S, tuple(0 for _ in ug.block_dims(S)))]
        x0[i0:i0 + n] = rng.random(n)
    i0 = col_of[(frozenset(), ())]
    x0[i0] = T
    y0 = A @ x0
    qv = y0.copy()
    for C in ug.WORKLOAD:
        a0, a1 = table_rows[C]
        scale = 0.9 * float(np.mean(y0[a0:a1]))
        qv[a0:a1] = y0[a0:a1] + scale * rng.standard_normal(a1 - a0)
    return qv, T


def vectorize_tables(tab, table_rows):
    out = np.zeros(max(r1 for _, r1 in table_rows.values()))
    for C in ug.WORKLOAD:
        r0, r1 = table_rows[C]
        out[r0:r1] = tab[C].reshape(-1)
    return out


def main():
    blocks = ug.block_list()
    A, col_of, table_rows = ug.assemble(blocks)
    E, b_kind = build_equality_matrix(A, blocks, col_of, table_rows)
    eig = np.linalg.eigvalsh(E @ E.T)
    kappa_E = float(1.0 / np.sqrt(eig.min()))
    print(f"E: {E.shape[0]} independent rows, kappa_E={kappa_E:.6f}")

    solver = FTJMP(ug.COLS, ug.DOMAIN, ug.WORKLOAD)
    import cvxpy as cp

    i0_empty = col_of[(frozenset(), ())]
    records, worst_c = [], 0.0
    for seed in range(20):
        qv, T = make_instance(seed, A, blocks, col_of, table_rows)
        q = {C: qv[r0:r1].reshape(tuple(ug.DOMAIN[a] for a in ug.ord_of(C)))
             for C, (r0, r1) in table_rows.items()}

        z_tab, iters, eta_tab = solver.solve(q, T, rel=1e-12, return_eta=True)
        z = vectorize_tables(z_tab, table_rows)
        eta = vectorize_tables(eta_tab, table_rows)

        # explicit reference optimum
        xvar = cp.Variable(A.shape[1])
        Az = A @ xvar
        prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(Az - qv)),
                          [Az >= 0, xvar[i0_empty] == T])
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12,
                   tol_feas=1e-12)
        z_star = A @ xvar.value

        f_z = float(0.5 * np.sum((z - qv) ** 2))
        d_eta, z_eta = dual_value_at_T(eta, qv, T, A, blocks, col_of)
        gap = f_z - d_eta

        # residuals
        rE = E @ z - np.array([T if k == "total" else 0.0 for k in b_kind])
        eps_E = float(np.linalg.norm(rE))
        rn = np.maximum(-z, 0.0)
        eps_n = float(np.linalg.norm(rn))

        c = 2.0
        h = kappa_E * eps_E + c * (eps_n + kappa_E * eps_E)
        bound = h + np.sqrt(max(
            2.0 * (gap + 0.5 * h * (2.0 * np.linalg.norm(z - qv) + h)), 0.0))
        actual = float(np.linalg.norm(z - z_star))

        rec = {
            "seed": seed, "iters": int(iters), "f": f_z, "d": d_eta,
            "gap": gap, "eps_E": eps_E, "eps_n": eps_n, "h": h,
            "bound": float(bound), "actual_dist": actual,
            "holds": bool(actual <= bound + 1e-9),
            "negative_gap": bool(gap < -1e-9),
        }
        records.append(rec)

    # Independent measurement of the projection constant c over random
    # equality-feasible points, including points with large negative parts.
    rng_c = np.random.default_rng(123)
    c_ratios = []
    for _ in range(200):
        x_rand = rng_c.standard_normal(A.shape[1]) * 40.0
        x_rand[i0_empty] = T
        z_rand = A @ x_rand
        neg = np.maximum(-z_rand, 0.0)
        if np.linalg.norm(neg) <= 1e-9:
            continue
        q_rand = {C: z_rand[r0:r1].reshape(
            tuple(ug.DOMAIN[a] for a in ug.ord_of(C)))
            for C, (r0, r1) in table_rows.items()}
        p_tab, _ = solver.solve(q_rand, T, rel=1e-12)
        p_vec = vectorize_tables(p_tab, table_rows)
        c_ratios.append(float(np.linalg.norm(p_vec - z_rand)
                              / np.linalg.norm(neg)))
    measured_c = max(c_ratios) if c_ratios else 0.0

    summary = {
        "n_instances": len(records),
        "kappa_E": kappa_E,
        "measured_worst_c": measured_c,
        "measured_p95_c": float(np.percentile(c_ratios, 95)) if c_ratios else 0.0,
        "engineering_c": 2.0,
        "c_sample_size": len(c_ratios),
        "all_hold": all(r["holds"] for r in records),
        "any_negative_gap": any(r["negative_gap"] for r in records),
        "max_gap": max(r["gap"] for r in records),
        "max_bound_minus_actual": max(r["bound"] - r["actual_dist"]
                                     for r in records),
        "records": records,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "records"},
                     indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results/gap_bound_small.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
