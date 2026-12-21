#!/usr/bin/env python3
"""Generate the compact main-text chart pack from frozen result files."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "ft-jmp-staging"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def box(ax, xy, width, height, text, facecolor, edgecolor="#444444", fontsize=10.5):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.1, edgecolor=edgecolor, facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2, y + height / 2, text,
        ha="center", va="center", fontsize=fontsize, color="#222222",
        wrap=True,
    )


def arrow(ax, start, end, color="#555555", style="-|>", linewidth=1.2, linestyle="-"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=12,
        color=color, linewidth=linewidth, linestyle=linestyle,
        shrinkA=2, shrinkB=2,
    ))


def make_framework() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    left = FancyBboxPatch(
        (2, 13), 54, 79, boxstyle="round,pad=0.01,rounding_size=0.02",
        fill=False, linestyle="--", linewidth=1.4, edgecolor="#888888",
    )
    right = FancyBboxPatch(
        (61, 13), 37, 79, boxstyle="round,pad=0.01,rounding_size=0.02",
        fill=False, linestyle="--", linewidth=1.4, edgecolor="#888888",
    )
    ax.add_patch(left)
    ax.add_patch(right)
    ax.text(4, 87, "Accounted private release mechanism", color="#666666", fontsize=11.5)
    ax.text(63, 87, "Post-processing", color="#666666", fontsize=11.5)

    box(ax, (4, 68), 13, 11, "Sensitive\nrecords", "#F8D7DA")
    box(ax, (20, 68), 14, 11, "Query/workload\nselection", "#FFF3CD")
    box(ax, (37, 68), 16, 11, "Noisy private\nmeasurements", "#DDEBF7")
    box(ax, (17, 45), 36, 11, "AIM / GReM reconstruction", "#E2F0D9")
    box(ax, (17, 22), 36, 11, "Released IVW tables q\nand noisy total T", "#EADCF8")

    arrow(ax, (17, 73.5), (20, 73.5))
    arrow(ax, (34, 73.5), (37, 73.5))
    arrow(ax, (45, 68), (38, 56))
    arrow(ax, (35, 45), (35, 33))

    box(ax, (65, 70), 29, 10, "Matrix-free restarted\ndual APG solver", "#D9EAD3")
    box(ax, (65, 56), 29, 9, "Finite candidate z and eta", "#D9E2F3")
    box(ax, (63, 39), 15.5, 10, "KKT and distance\ndiagnostics", "#E7EEF7", fontsize=9.4)
    box(ax, (81.5, 39), 14.5, 10, "Segment correction\nand release gate", "#FCE5CD", fontsize=9.4)
    box(ax, (68, 22), 24, 10, "Released nonnegative,\nconsistent tables", "#F4E1D2")

    arrow(ax, (53, 27.5), (65, 75), color="#444444", linewidth=1.4)
    ax.text(58.2, 53, "q, T only", rotation=67, ha="center", va="center", fontsize=10.5, color="#444444")
    arrow(ax, (79.5, 70), (79.5, 65))
    arrow(ax, (73, 56), (70.8, 49))
    arrow(ax, (86, 56), (88.8, 49))
    arrow(ax, (88.8, 39), (83, 32))

    ax.text(
        50, 5.2,
        "No additional privacy budget. True counts are used only for offline evaluation.",
        ha="center", va="center", fontsize=10.5, color="#9C2D2A",
    )
    fig.tight_layout()
    fig.savefig(HERE / "fig_framework_ftjmp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_scaling() -> None:
    records = [
        json.loads(line)
        for line in (REPO / "results" / "scale_results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    records.sort(key=lambda d: d["total_cells"])
    cells = np.array([d["total_cells"] for d in records], dtype=float)
    per_step = np.array([d["solve_s"] / d["iters"] for d in records])
    memory = np.array([d["peak_mib"] for d in records])

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55))

    for ax, y, color, slope_text, ylabel in [
        (axes[0], per_step, "#2C7FB8", r"$3.59\times10^{-7}$ s cell$^{-1}$ update$^{-1}$", "s per update"),
        (axes[1], memory, "#31A354", r"$6.89\times10^{-5}$ MiB cell$^{-1}$", "Peak RSS (MiB)"),
    ]:
        coef = np.polyfit(cells, y, 1)
        pred = np.polyval(coef, cells)
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        xx = np.linspace(cells.min(), cells.max(), 200)
        ax.scatter(cells, y, color=color, s=34, zorder=3)
        ax.plot(xx, np.polyval(coef, xx), color=color, alpha=0.55, linewidth=1.6)
        ax.set_xlabel("Released cells")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.text(
            0.04, 0.96, f"{slope_text}\n$R^2={r2:.3f}$",
            transform=ax.transAxes, va="top", ha="left", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.9),
        )

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Per-update runtime")
    axes[1].set_title("Solve-stage process memory")
    axes[1].ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
    fig.tight_layout()
    fig.savefig(HERE / "fig_scaling_main.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_restart() -> None:
    path = REPO / "audit" / "results" / "r7_restart_three_method_summary.csv"
    rows = list(csv.DictReader(path.open()))
    ks = [128, 256, 512]
    methods = [
        ("Dykstra", "Dykstra", "#7F7F7F", "////"),
        ("FISTA without restart", "FISTA", "#F28E2B", ""),
        ("FISTA with adaptive restart", "Restarted FISTA", "#59A14F", ""),
    ]
    values: dict[tuple[int, str], int] = {}
    capped: set[tuple[int, str]] = set()
    for row in rows:
        key = (int(row["K"]), row["method"])
        values[key] = int(row["iters"])
        if row["exit"] == "time cap":
            capped.add(key)

    x = np.arange(len(ks))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.1, 3.85))
    for i, (method, label, color, hatch) in enumerate(methods):
        offset = (i - 1) * width
        ys = [values[(k, method)] for k in ks]
        bars = ax.bar(x + offset, ys, width, label=label, color=color, hatch=hatch, edgecolor="#555555", linewidth=0.6)
        for bar, k in zip(bars, ks):
            if (k, method) in capped:
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.08,
                    "cap", ha="center", va="bottom", fontsize=9.5, color="#8B2E2E",
                )

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylabel("Terminal iterations")
    ax.set_title("Momentum and adaptive restart on one Loans transcript")
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.legend(frameon=False, ncol=1, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_restart_loans_main.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_framework()
    make_scaling()
    make_restart()
    print("chart pack written to", HERE)
