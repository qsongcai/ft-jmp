"""One AIM+GReM (CRP + IVW) transcript for NLTCS, Salary, and Titanic.

The upstream GReM implementation is the public ``tens_daderp`` package. Point
the AIM_DADERP_PATH environment variable at a checkout to use its source tree,
or install the package and leave the variable unset. Input tables are read from
the repository data directory (overridable through FTJMP_DATA_DIR).
"""
import os
import sys
import contextlib
from itertools import combinations
from math import prod

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA

_upstream = os.environ.get("AIM_DADERP_PATH")
if _upstream:
    _src = os.path.join(_upstream, "src")
    sys.path.insert(0, _src if os.path.isdir(_src) else _upstream)

import numpy as np
import pandas as pd
from tens_daderp.tens_query import ShapeManager
from tens_daderp.aim_daderp import aim_daderp
from tens_daderp.cdp2adp import cdp_rho
from tens_daderp.measurement import get_marg

DELTA = 1e-9

DATASETS = {
    "nltcs": ("nltcs.csv", 60, frozenset()),
    "salary": ("salary.csv", 15, frozenset(["first-name"])),
    "titanic": ("titanic.csv", 40, frozenset()),
}


def build_workload(cols, domain, K, exclude=frozenset()):
    use_cols = [c for c in cols if c not in exclude]
    base = [frozenset(c) for c in combinations(use_cols, 3)]
    indexed = list(enumerate(base))
    indexed.sort(key=lambda x: (prod(domain[a] for a in x[1]), x[0]))
    selected = sorted(indexed[:K], key=lambda x: x[0])
    return [t for _, t in selected]


def run_newds(name, epsilon, seed, verbose=False, k=None):
    csv_name, K, exclude = DATASETS[name]
    if k is not None:
        K = k
    io_ctx = (contextlib.nullcontext() if verbose else
              contextlib.redirect_stdout(__import__("io").StringIO()))
    with io_ctx:
        df = pd.read_csv(DATA / csv_name)
        cols = list(df.columns)
        domain = {c: int(df[c].max() + 1) for c in cols}
        shape_manager = ShapeManager(domain, cols)
        X = df.values
        workload = build_workload(cols, domain, K, exclude)
        rho = cdp_rho(epsilon, DELTA)
        model, l1, l2, maxl1 = aim_daderp(
            X, workload, rho, shape_manager, seed=seed,
            estimator="IVW", mode="CRP")

    ivw = {C: model.project(C) for C in workload}
    N = float(model.project(frozenset()))
    T = max(N, 0.0)

    rng = np.random.default_rng(seed)
    true = {C: get_marg(X, shape_manager, C, rng) for C in workload}
    return {
        "name": name,
        "workload": workload,
        "cols": cols,
        "domain": domain,
        "ivw": ivw,
        "N": N,
        "T": T,
        "true": true,
        "n": X.shape[0],
        "K": K,
    }
