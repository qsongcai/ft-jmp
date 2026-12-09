"""Honest scaling analysis on the real Loans matrix-free measurements.

Separates three quantities and fits each against the number of cells:
  * per-iteration time and peak memory: near linear,
  * total solve time: superlinear because the iteration count grows.
The corrected claim is therefore limited to per-iteration and memory scaling.
"""
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS, FIGURES

SRC = RESULTS / "scale_results.jsonl"
OUT = FIGURES


def load():
    rows = [json.loads(line) for line in open(SRC)]
    cells = np.array([r["total_cells"] for r in rows], float)
    iters = np.array([r["iters"] for r in rows], float)
    solve = np.array([r["solve_s"] for r in rows], float)
    mem = np.array([r["peak_mib"] for r in rows], float)
    per_iter = solve / iters
    return cells, iters, solve, per_iter, mem


def linfit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = slope * x + intercept
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return slope, intercept, 1 - ss_res / ss_tot


def powerfit(x, y):
    bx, by = np.log(x), np.log(y)
    b, a = np.polyfit(bx, by, 1)
    return b, np.exp(a)


def main():
    cells, iters, solve, per_iter, mem = load()

    s_t, i_t, r_t = linfit(cells, per_iter)
    s_m, i_m, r_m = linfit(cells, mem)
    exponent, coef = powerfit(cells, solve)

    print("per-iteration time: slope=%.3e intercept=%.4f R2=%.4f"
          % (s_t, i_t, r_t))
    print("peak memory (MiB):  slope=%.3e intercept=%.3f R2=%.4f"
          % (s_m, i_m, r_m))
    print("total solve time power law: time ~ %.3e cells^%.3f" % (coef, exponent))
    print("iteration count: %d to %d (%.1fx)" % (iters.min(), iters.max(),
          iters.max() / iters.min()))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].scatter(cells, per_iter, color="#1f77b4")
    ax[0].plot(cells, s_t * cells + i_t, color="#1f77b4", alpha=0.5)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_title("Per-iteration time (s), near linear")
    ax[0].set_xlabel("cells"); ax[0].set_ylabel("seconds per iteration")

    ax[1].scatter(cells, mem, color="#2ca02c")
    ax[1].plot(cells, s_m * cells + i_m, color="#2ca02c", alpha=0.5)
    ax[1].set_title("Peak memory (MiB), near linear")
    ax[1].set_xlabel("cells"); ax[1].set_ylabel("MiB")

    ax[2].scatter(cells, solve, color="#d62728")
    ax[2].plot(cells, coef * cells ** exponent, color="#d62728", alpha=0.5,
               label="power %.2f" % exponent)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_title("Total solve time (s), superlinear")
    ax[2].set_xlabel("cells"); ax[2].set_ylabel("total seconds")
    ax[2].legend()

    fig.tight_layout()
    fig.savefig(f"{OUT}/scaling_honest.png", dpi=150)
    print("saved scaling_honest.png")


if __name__ == "__main__":
    main()
