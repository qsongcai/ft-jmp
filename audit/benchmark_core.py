"""Core benchmark: controlled graph generation, four solvers, common stopping.

All methods solve the same FT-JMP problem on the same input and use the same
target tolerance. The explicit methods materialize the equality matrix or its
pseudoinverse; the matrix-free method does not.
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import cvxpy as cp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP
from explicit_model import ExplicitModel

T = 100.0
TOL = 1e-8


# ----------------------------------------------------------------------
# Problem generation
# ----------------------------------------------------------------------
def make_problem(structure, n_attr, domain_size=3, noise=0.18, seed=11):
    rng = np.random.default_rng(seed)
    cols = [f"a{i}" for i in range(n_attr)]
    domain = {a: domain_size for a in cols}

    edges = []
    if structure == "chain":
        edges = [(i, i + 1) for i in range(n_attr - 1)]
    elif structure == "star":
        edges = [(0, i) for i in range(1, n_attr)]
    elif structure == "cyclic":
        edges = [(i, i + 1) for i in range(n_attr - 1)]
        edges += [(i, i + 2) for i in range(n_attr - 2)]
    elif structure == "disconnected":
        h = n_attr // 2
        edges = [(i, i + 1) for i in range(0, h - 1)]
        edges += [(i, i + 1) for i in range(h, n_attr - 1)]
    else:
        raise ValueError(structure)

    workload = [frozenset((cols[i], cols[j])) for i, j in edges]

    # latent joint distribution over the full attribute space
    full = tuple(domain[a] for a in cols)
    p = rng.dirichlet(np.ones(int(np.prod(full))))
    joint = (T * p).reshape(full)

    tables = {}
    for C in workload:
        keep = [i for i, a in enumerate(cols) if a in C]
        axes = tuple(i for i in range(len(cols)) if i not in keep)
        tables[C] = joint.sum(axis=axes)
        tables[C] = tables[C] + rng.normal(0.0, noise * T, size=tables[C].shape)
    return cols, domain, workload, tables


def total_cells(cols, domain, workload):
    return int(sum(np.prod([domain[a] for a in C]) for C in workload))


# ----------------------------------------------------------------------
# Solvers; each returns (candidate dict, iterations, build_s, solve_s)
# ----------------------------------------------------------------------
def run_ftjmp(cols, domain, workload, tables):
    t0 = time.perf_counter()
    solver = FTJMP(cols, domain, workload)
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    z, iters = solver.solve(tables, T, tol=TOL)
    solve = time.perf_counter() - t0
    return z, iters, build, solve


def run_explicit_qp(cols, domain, workload, tables, solver_name):
    t0 = time.perf_counter()
    model = ExplicitModel(cols, domain, workload, T)
    qv = model.flatten(tables)
    build = time.perf_counter() - t0

    z = cp.Variable(model.d)
    constraints = [model.A @ z == model.b, z >= 0]
    problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(z - qv)), constraints)
    t0 = time.perf_counter()
    if solver_name == "CLARABEL":
        problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10,
                      tol_gap_rel=1e-10, tol_feas=1e-10)
    else:
        problem.solve(solver=cp.OSQP, eps_abs=1e-10, eps_rel=1e-10,
                      max_iter=200000, verbose=False)
    solve = time.perf_counter() - t0
    iters = getattr(problem.solver_stats, "num_iters", 0)
    return model.unflatten(z.value), int(iters), build, solve


def run_dykstra(cols, domain, workload, tables):
    t0 = time.perf_counter()
    model = ExplicitModel(cols, domain, workload, T)
    qv = model.flatten(tables)
    A = model.A.toarray()
    # affine projection via pseudoinverse, redundancy tolerated
    AAt_pinv = np.linalg.pinv(A @ A.T)

    def p_affine(y):
        return y - A.T @ (AAt_pinv @ (A @ y - model.b))

    build = time.perf_counter() - t0
    x = qv.copy()
    correction = np.zeros_like(qv)
    t0 = time.perf_counter()
    it = 0
    for it in range(1, 50000):
        y = p_affine(x + correction)
        correction = x + correction - y
        x = np.maximum(y, 0.0)
        res = model.primal_residuals(x)
        if (res["max_equality_residual"] < 1e-10
                and res["max_nonneg_violation"] < 1e-10):
            break
    solve = time.perf_counter() - t0
    return model.unflatten(x), it, build, solve


METHODS = {
    "FTJMP": run_ftjmp,
    "CLARABEL": lambda c, d, w, t: run_explicit_qp(c, d, w, t, "CLARABEL"),
    "OSQP": lambda c, d, w, t: run_explicit_qp(c, d, w, t, "OSQP"),
    "DYKSTRA": run_dykstra,
}
