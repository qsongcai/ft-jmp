"""One AIM+GReM (CRP + IVW) transcript on Adult, for the TSTR experiment.

The upstream AIM+GReM implementation is not redistributed with this repository.
Point ``AIM_DADERP_PATH`` at a checkout of
https://github.com/Miguel-Fuentes/tens_daderp (see ``audit/loans_transcript.py``
for the same convention). The clean Adult table is expected at
``<AIM_DADERP_PATH>/data/clean/adult.csv``; ``prepare_adult56.py
--aim-data-dir`` writes it there.

The transcript is measured on the full dataset, not on a training split. The
train/test split used for scoring is drawn afterwards by ``tstr_run.py``, so the
held-out records enter the released marginals. See Section S5.2 of the
supplement for the consequences.
"""
import contextlib
import io
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AIM = Path(os.environ.get("AIM_DADERP_PATH", HERE.parents[1] / "tens_daderp"))
sys.path.insert(0, str(AIM / "src"))
os.chdir(AIM / "scripts")

import numpy as np

from tens_daderp.tens_query import ShapeManager
from tens_daderp.aim_daderp import aim_daderp
from tens_daderp.workload import all_k_way
from tens_daderp.data import load_dataset
from tens_daderp.cdp2adp import cdp_rho
from tens_daderp.measurement import get_marg

DELTA = 1e-9


def run_transcript(epsilon, seed, verbose=False):
    ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with ctx:
        df, domain = load_dataset("adult")
        cols = list(df.columns)
        shape_manager = ShapeManager(domain, cols)
        X = df.values
        workload = [frozenset(w) for w in all_k_way(cols, 3)]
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
        "workload": workload,
        "cols": cols,
        "domain": domain,
        "ivw": ivw,
        "N": N,
        "T": T,
        "true": true,
        "n": X.shape[0],
        "reported_l1": l1,
    }
