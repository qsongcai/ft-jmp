"""Plot pairwise one-/two-way marginal L1 overlap diagnostics.

The input is the pickle archive written by the paired NLTCS/Salary/Titanic
benchmark.  Each seed contributes the maximum pairwise overlap discrepancy
over shared one- and two-way marginals, normalized by the record count.
This benchmark statistic is distinct from the all-subset cellwise range used
by audit/cert_matrixfree.py.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DATASET_LABELS = {
    "nltcs": "NLTCS",
    "salary": "Salary",
    "titanic": "Titanic",
}

METHOD_STYLE = {
    "IVW": {"label": "Original IVW", "color": "#555555", "marker": "s"},
    "SIMPLEX": {"label": "Tablewise simplex", "color": "#b35806", "marker": "D"},
    "FTJMP": {"label": "FT-JMP", "color": "#006d77", "marker": "o"},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="newds_results_all.pkl")
    parser.add_argument("--output", required=True, help="PNG output path")
    parser.add_argument("--epsilon", type=float, default=0.1)
    args = parser.parse_args()

    with Path(args.input).open("rb") as handle:
        records = pickle.load(handle)

    datasets = [name for name in DATASET_LABELS if any(
        r.get("name") == name and abs(r.get("epsilon", np.nan) - args.epsilon) < 1e-12
        for r in records
    )]
    y_positions = np.arange(len(datasets))[::-1]
    offsets = {"IVW": 0.16, "SIMPLEX": 0.0, "FTJMP": -0.16}

    fig, ax = plt.subplots(figsize=(6.4, 3.15), dpi=300)
    for method, style in METHOD_STYLE.items():
        for y, dataset in zip(y_positions, datasets):
            values = np.array([
                float(np.max(r["overlap"][method]))
                for r in records
                if r.get("name") == dataset
                and abs(r.get("epsilon", np.nan) - args.epsilon) < 1e-12
            ])
            if values.size == 0:
                continue
            jitter = ((np.arange(values.size) % 5) - 2) * 0.018
            ax.scatter(
                values,
                np.full(values.size, y + offsets[method]) + jitter,
                s=24,
                alpha=0.72,
                linewidths=0,
                color=style["color"],
                marker=style["marker"],
                label=style["label"] if y == y_positions[-1] else None,
                zorder=3,
            )
            ax.scatter(
                [values.max()],
                [y + offsets[method]],
                s=58,
                facecolors="none",
                edgecolors=style["color"],
                linewidths=1.1,
                marker=style["marker"],
                zorder=4,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([DATASET_LABELS[d] for d in datasets])
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 3.0)
    ax.set_xlabel("Pairwise normalized marginal $L_1$ discrepancy (log scale)")
    ax.grid(axis="x", which="major", color="#dddddd", linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=3,
        fontsize=9,
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.tight_layout()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
