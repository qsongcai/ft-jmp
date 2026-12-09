"""Negative mass of the raw IVW transcript across all dataset/budget/seed.

Runs the real AIM+GReM transcript generator and records the negative cell
count, fraction, and negative mass, then merges with the paired L1 difference.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import AUDIT_RESULTS

AUDIT = AUDIT_RESULTS

from newds_transcript import run_newds

DATASETS = ["nltcs", "salary", "titanic"]
BUDGETS = [0.1, 1.0, 4.0]
SEEDS = list(range(1001, 1011))


def main():
    rows = []
    for name in DATASETS:
        for eps in BUDGETS:
            for seed in SEEDS:
                t0 = time.time()
                tr = run_newds(name, eps, seed)
                ivw = np.concatenate([v.reshape(-1)
                                      for v in tr["ivw"].values()])
                neg = ivw < 0
                rows.append({
                    "dataset": name,
                    "epsilon": eps,
                    "seed": seed,
                    "cells": len(ivw),
                    "neg_cells": int(neg.sum()),
                    "neg_cell_fraction": float(neg.mean()),
                    "neg_mass": float(-ivw[neg].sum()),
                    "neg_mass_over_T": float(-ivw[neg].sum() / tr["T"]),
                    "run_s": round(time.time() - t0, 2),
                })
    df = pd.DataFrame(rows)
    df.to_csv(f"{AUDIT}/negative_mass.csv", index=False)
    print(df.groupby(["dataset", "epsilon"])[
        ["neg_cell_fraction", "neg_mass_over_T"]].mean().round(4))
    print("saved negative_mass.csv")


if __name__ == "__main__":
    main()
