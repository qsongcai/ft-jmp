"""Paired utility analysis on identical DP noise realizations.

Each pkl record holds the four methods for one (dataset, budget, seed). The
comparison is therefore paired: the FT-JMP and SIMP L1 errors come from the same
noise draw. We report the paired difference, t and bootstrap confidence
intervals, win counts, and the SIMP overlap error, across the 90 records.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, AUDIT_RESULTS, FIGURES

OUT = AUDIT_RESULTS
PICKLE = RESULTS / "newds_results_all.pkl"


def load_records():
    records = pickle.load(open(PICKLE, "rb"))
    rows = []
    for r in records:
        rows.append({
            "dataset": r["name"],
            "epsilon": r["epsilon"],
            "seed": r["seed"],
            "l1_simp": r["utility"]["SIMPLEX"]["mean_l1"],
            "l1_ft": r["utility"]["FTJMP"]["mean_l1"],
            "simp_overlap_max": float(np.max(r["overlap"]["SIMPLEX"])),
            "ft_overlap_max": float(np.max(r["overlap"]["FTJMP"])),
        })
    return pd.DataFrame(rows)


def paired_summary(df):
    out = []
    for (name, eps), g in df.groupby(["dataset", "epsilon"]):
        delta = (g["l1_ft"] - g["l1_simp"]).values  # negative: FT better
        n = len(delta)
        mean = delta.mean()
        sd = delta.std(ddof=1)
        t_crit = 2.262 if n == 10 else 1.96
        t_lo, t_hi = mean - t_crit * sd / np.sqrt(n), mean + t_crit * sd / np.sqrt(n)

        # bootstrap percentile interval
        rng = np.random.default_rng(0)
        boots = np.array([delta[rng.integers(0, n, n)].mean()
                          for _ in range(5000)])
        b_lo, b_hi = np.percentile(boots, [2.5, 97.5])

        out.append({
            "dataset": name,
            "epsilon": eps,
            "n": n,
            "mean_delta": mean,
            "t_CI": f"[{t_lo:.5f}, {t_hi:.5f}]",
            "boot_CI": f"[{b_lo:.5f}, {b_hi:.5f}]",
            "ft_wins": int(np.sum(delta < 0)),
            "simp_overlap_max": g["simp_overlap_max"].max(),
            "ft_overlap_max": g["ft_overlap_max"].max(),
        })
    return pd.DataFrame(out)


def make_figure(df):
    order = df.groupby(["dataset", "epsilon"]).groups.keys()
    labels, data = [], []
    for (name, eps), g in df.groupby(["dataset", "epsilon"], sort=True):
        labels.append(f"{name}\nε={eps}")
        data.append((g["l1_ft"] - g["l1_simp"]).values)

    fig, ax = plt.subplots(figsize=(11, 5))
    bp = ax.boxplot(data, tick_labels=labels, showmeans=True, patch_artist=True,
                    meanprops=dict(marker="D", markerfacecolor="red",
                                   markeredgecolor="red", markersize=6))
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfe0f5")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("paired L1 difference (FT-JMP − SIMP)")
    ax.set_title("Paired utility on identical noise; below zero favors FT-JMP")
    plt.xticks(rotation=20, fontsize=9)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(FIGURES / "paired_utility.png", dpi=150)


def main():
    df = load_records()
    summary = paired_summary(df)
    summary.to_csv(f"{OUT}/paired_utility_summary.csv", index=False)
    make_figure(df)
    print(summary.to_string(index=False))
    print("\nsaved paired_utility_summary.csv and paired_utility.png")


if __name__ == "__main__":
    main()
