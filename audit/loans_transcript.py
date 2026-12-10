"""One AIM+GReM (CRP + IVW) transcript on the reconstructed Loans subset.

The reconstructed integer-encoded subset (loans_orig.csv) and its domain
(loans_orig_domain.json) are not redistributed; see data/README.md. Their
directory is taken from FTJMP_LOANS_DATA_DIR and defaults to the directory
holding this script.
"""
import contextlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("AIM_DADERP_PATH", HERE.parents[1] / "tens_daderp"))
LOANS_DATA = Path(os.environ.get("FTJMP_LOANS_DATA_DIR", HERE))
sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO / "scripts")

import numpy as np
import pandas as pd
from tens_daderp.tens_query import ShapeManager
from tens_daderp.aim_daderp import aim_daderp
from tens_daderp.cdp2adp import cdp_rho

sys.path.insert(0, str(HERE))
from loans_workload import loans_workload

DELTA = 1e-9


def run_loans_transcript(epsilon, seed, K=128, verbose=False):
    io_ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(
        __import__("io").StringIO())
    with io_ctx:
        df = pd.read_csv(LOANS_DATA / "loans_orig.csv")
        domain = json.load(open(LOANS_DATA / "loans_orig_domain.json"))
        cols = list(df.columns)
        # keep only the columns that the domain really contains, in frame order
        domain = {c: domain[c] for c in cols}
        shape_manager = ShapeManager(domain, cols)
        X = df.values
        workload = [frozenset(t) for t in loans_workload(K)]
        rho = cdp_rho(epsilon, DELTA)
        model, l1, l2, maxl1 = aim_daderp(
            X, workload, rho, shape_manager, seed=seed,
            estimator="IVW", mode="CRP")

    ivw = {C: model.project(C) for C in workload}
    N = float(model.project(frozenset()))
    T = max(N, 0.0)

    rng = np.random.default_rng(seed)
    from tens_daderp.measurement import get_marg
    true = {C: get_marg(X, shape_manager, C, rng) for C in workload}

    return {
        "workload": workload,
        "cols": cols,
        "domain": domain,
        "ivw": ivw,
        "N": N,
        "T": T,
        "true": true,
        "n": X.shape[0],
        "reported_l1": l1,
        "K": K,
    }
