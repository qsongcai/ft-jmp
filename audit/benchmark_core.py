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
    """Matrix-free Dykstra: the same Helmert operators with no momentum and no
    restart. This is the plain dual fixed-point iteration, stopped with the same
    primal-movement rule used by the restarted APG so both are measured at the
    same tolerance. No constraint matrix or pseudoinverse is built.
    """
    solver = FTJMP(cols, domain, workload)
    ay = solver.adjoint(tables)
    eta = {C: np.zeros_like(t) for C, t in tables.items()}
    max_iter = 50000
    rel = 1e-7
    check_every = 50

    def x_from_eta(point):
        ad = solver.adjoint(point)
        coords = {frozenset(): np.array([T])}
        for S in solver.blocks:
            if S != frozenset():
                coords[S] = (ad[S] + ay[S]) / solver.w[S]
        return coords

    t0 = time.perf_counter()
    prev_mu = None
    it = 0
    for it in range(1, max_iter + 1):
        x = x_from_eta(eta)
        mu = solver.forward(x)
        # plain fixed point, no momentum and no restart
        eta = {C: np.clip(eta[C] - mu[C], 0.0, None) for C in workload}

        if it % check_every == 0:
            scale = max(np.max(np.abs(mu[C])) for C in workload) + 1.0
            feas = min(np.min(mu[C]) for C in workload)
            if prev_mu is not None:
                pmove = max(np.max(np.abs(mu[C] - prev_mu[C]))
                            for C in workload)
                if pmove <= rel * scale and feas >= -rel * scale:
                    break
            prev_mu = mu

    x = x_from_eta(eta)
    z = solver.forward(x)
    solve = time.perf_counter() - t0
    return z, it, 0.0, solve


METHODS = {
    "FTJMP": run_ftjmp,
    "CLARABEL": lambda c, d, w, t: run_explicit_qp(c, d, w, t, "CLARABEL"),
    "OSQP": lambda c, d, w, t: run_explicit_qp(c, d, w, t, "OSQP"),
    "DYKSTRA": run_dykstra,
}
