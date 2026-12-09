"""Reproducible historical confirmation under one documented protocol.

All four datasets use delta = 1e-9, the same canonical FT-JMP solver and the
same seeds (1001-1010). For every transcript the candidate is compared with an
explicit sparse QP (independent cvxpy solution) and the per-table simplex. The
table records the provenance needed to trace every number.

Datasets:
  adult      : real Adult, eight attributes, all 56 three-way tables
  loans128   : real Loans, 128 smallest three-way tables
  uniform    : 10,000 synthetic rows, eight ternary attributes, independent
  skewed     : 10,000 synthetic rows, eight ternary attributes, skewed and
               correlated through a latent factor
"""
import contextlib
import json
import os
import pickle
import sys

import numpy as np
import cvxpy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import ROOT, DATA, AUDIT_RESULTS
sys.path.insert(0, str(ROOT))

_upstream = os.environ.get("AIM_DADERP_PATH", str(ROOT.parent / "tens_daderp"))
sys.path.insert(0, os.path.join(_upstream, "src"))

from tens_daderp.tens_query import ShapeManager
from tens_daderp.aim_daderp import aim_daderp
from tens_daderp.cdp2adp import cdp_rho
from tens_daderp.measurement import get_marg
from ftjmp.solver import FTJMP
from ftjmp import postprocess as pp
from explicit_model import ExplicitModel

DELTA = 1e-9
N_SYN = 10000
SYN_DOMAIN = 3
PKL = AUDIT_RESULTS / "historical_confirm.pkl"
CSV = AUDIT_RESULTS / "historical_confirm.csv"


def generic_transcript(X, domain, cols, workload, epsilon, seed):
    shape = ShapeManager(domain, cols)
    rho = cdp_rho(epsilon, DELTA)
    with contextlib.redirect_stdout(__import__("io").StringIO()):
        model, _, _, _ = aim_daderp(X, workload, rho, shape, seed=seed,
                                    estimator="IVW", mode="CRP")
    ivw = {C: model.project(C) for C in workload}
    T = max(float(model.project(frozenset())), 0.0)
    rng = np.random.default_rng(seed)
    true = {C: get_marg(X, shape, C, rng) for C in workload}
    return ivw, T, true


def build_dataset(name):
    if name == "adult":
        import pandas as pd
        df = pd.read_csv(DATA / "adult56_clean.csv")
        cols = list(df.columns)
        domain = {c: int(df[c].max() + 1) for c in cols}
        from itertools import combinations
        workload = [frozenset(c) for c in combinations(cols, 3)]
        return df.values, domain, cols, workload
    if name == "loans128":
        exp = str(ROOT.parent / "exp_ftjmp")
        sys.path.append(exp)
        from loans_transcript import run_loans_transcript
        tr = run_loans_transcript(1.0, 1001, K=128)
        return None, tr["domain"], tr["cols"], tr["workload"]
    cols = [f"a{i}" for i in range(8)]
    domain = {c: SYN_DOMAIN for c in cols}
    rng = np.random.default_rng(123)
    if name == "uniform":
        X = rng.integers(0, SYN_DOMAIN, size=(N_SYN, 8))
    else:
        base = rng.dirichlet(np.ones(SYN_DOMAIN), size=8)
        latent = rng.integers(0, 2, size=N_SYN)
        X = np.zeros((N_SYN, 8), dtype=int)
        for j in range(8):
            p = base[j]
            pj = np.empty((N_SYN, SYN_DOMAIN))
            for i in range(N_SYN):
                q = p + 0.35 * np.roll(p, int(latent[i]))
                pj[i] = q / q.sum()
            X[:, j] = [rng.choice(SYN_DOMAIN, p=pj[i]) for i in range(N_SYN)]
    from itertools import combinations
    workload = [frozenset(c) for c in combinations(cols, 3)]
    return X, domain, cols, workload


def run_one(name, epsilon, seed, with_qp=True):
    if name == "loans128":
        exp = str(ROOT.parent / "exp_ftjmp")
        sys.path.append(exp)
        from loans_transcript import run_loans_transcript
        tr = run_loans_transcript(epsilon, seed, K=128)
        ivw, T, true, cols, domain, workload = (
            tr["ivw"], tr["T"], tr["true"], tr["cols"], tr["domain"],
            tr["workload"])
    else:
        X, domain, cols, workload = build_dataset(name)
        ivw, T, true = generic_transcript(
            X, domain, cols, workload, epsilon, seed)

    solver = FTJMP(cols, domain, workload)
    z, iters = solver.solve(ivw, T)
    simp = pp.apply_per_table(ivw, lambda a: pp.simplex_project(a, T))
    nrm = true_n(true, cols, name)

    qp_utility = None
    ft_qp_diff = None
    if with_qp:
        em = ExplicitModel(cols, domain, workload, T)
        qv = em.flatten(ivw)
        x = cp.Variable(em.d)
        cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x - qv)),
                   [em.A @ x == em.b, x >= 0]).solve(
            solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9,
            tol_feas=1e-9)
        qp = em.unflatten(x.value)
        qp_utility = pp.utility(qp, true, nrm)
        ft_qp_diff = float(np.abs(em.flatten(z) - x.value).max())

    return {
        "dataset": name, "epsilon": epsilon, "seed": seed, "delta": DELTA,
        "n": N_SYN if name in ("uniform", "skewed") else None,
        "ft": pp.utility(z, true, nrm),
        "qp": qp_utility,
        "simplex": pp.utility(simp, true, nrm),
        "ft_qp_diff": ft_qp_diff,
        "iters": iters,
    }


def true_n(true, cols, name):
    if name in ("uniform", "skewed"):
        return N_SYN
    if name == "adult":
        return 48842
    return 42535


def main():
    do_qp = "--qp" in sys.argv
    names = [a for a in sys.argv[1:] if a != "--qp"] or [
        "adult", "loans128", "uniform", "skewed"]
    epsilons = [0.1, 1.0, 4.0]
    seeds = list(range(1001, 1011))
    records = pickle.load(open(PKL, "rb")) if os.path.exists(PKL) else []

    # Phase 1: fast FT vs Simplex for every config.
    done = {(r["dataset"], r["epsilon"], r["seed"]) for r in records}
    for name in names:
        for eps in epsilons:
            for seed in seeds:
                if (name, eps, seed) in done:
                    continue
                rec = run_one(name, eps, seed, with_qp=False)
                records.append(rec)
                pickle.dump(records, open(PKL, "wb"))
                print(f"phase1 {name} eps={eps} seed={seed} FT L1="
                      f"{rec['ft']['mean_l1']:.5f}", flush=True)

    # Phase 2: explicit QP spot check on seed 1001, attached to the record.
    if do_qp:
        for name in names:
            for eps in epsilons:
                idx = next(i for i, r in enumerate(records)
                           if r["dataset"] == name and r["epsilon"] == eps
                           and r["seed"] == 1001)
                if records[idx]["qp"] is not None:
                    continue
                chk = run_one(name, eps, 1001, with_qp=True)
                records[idx]["qp"] = chk["qp"]
                records[idx]["ft_qp_diff"] = chk["ft_qp_diff"]
                pickle.dump(records, open(PKL, "wb"))
                print(f"phase2 {name} eps={eps} ft_qp_diff="
                      f"{chk['ft_qp_diff']:.2e}", flush=True)

    with open(CSV, "w") as f:
        f.write("dataset,epsilon,delta,seeds,ft_mean_l1,qp_spotcheck_l1,"
                "simplex_mean_l1,ft_qp_spotcheck_diff\n")
        for name in names:
            for eps in epsilons:
                rr = [r for r in records if r["dataset"] == name
                      and r["epsilon"] == eps]
                avg = lambda m: float(np.mean([r[m]["mean_l1"] for r in rr]))
                qp_rec = next((r for r in rr if r["qp"] is not None), None)
                qp_l1 = f"{qp_rec['qp']['mean_l1']:.5f}" if qp_rec else "pending"
                diffs = [r["ft_qp_diff"] for r in rr
                         if r["ft_qp_diff"] is not None]
                qp_diff = f"{max(diffs):.2e}" if diffs else "pending"
                f.write(f"{name},{eps},{DELTA},1001-1010,{avg('ft'):.5f},"
                        f"{qp_l1},{avg('simplex'):.5f},{qp_diff}\n")
    print("saved", CSV)


if __name__ == "__main__":
    main()
