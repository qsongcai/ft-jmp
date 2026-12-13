"""Redraw Figure 7 from the v2 Approx-PGM overlap trajectory (K=64).

Reads ``results/trace_K64.csv`` (three epsilon values, seed 1001, sampled
every 10 rounds) and plots the normalized overlap residual against the outer
round count. The FT-JMP arrival point is the independent-control residual
1.77e-15 on the identical K64 transcript.
"""
import csv
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import FIGURES

HERE = Path(__file__).resolve().parent
TRACE = HERE / "results" / "trace_K64.csv"
OUT = Path(os.environ.get("FTJMP_FIG7_OUT", FIGURES / "fig7_convergence.png"))

FTJMP_OVERLAP = 1.77e-15
EPS_ORDER = ["0.1", "1.0", "4.0"]

rows = list(csv.DictReader(open(TRACE)))
by = {e: [(int(r["round"]), float(r["max_overlap"])) for r in rows if r["epsilon"] == e]
      for e in EPS_ORDER}

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for i, e in enumerate(EPS_ORDER):
    xs = [p[0] for p in by[e]]
    ys = [p[1] for p in by[e]]
    ax[i].plot(xs, ys, color="#1f77b4", label="Approx-PGM")
    ax[i].scatter([2500], [FTJMP_OVERLAP], color="#d62728", marker="s",
                  s=60, zorder=5, label="FT-JMP")
    ax[i].set_title(f"epsilon={e}")
    ax[i].set_xlabel("Outer rounds")
    ax[i].set_yscale("log")
    ax[i].grid(True, alpha=0.3)
    ax[i].set_ylim(1e-15, 1)
ax[0].set_ylabel("Max overlap residual (log scale)")
ax[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"wrote {OUT}")
