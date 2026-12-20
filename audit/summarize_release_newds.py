"""Summarize the 90-run NewDS final-release audit.

The input CSV is produced by ``release_repair_newds.py``.  This script also
checks that its finite-solver L1 values match the frozen rel-1e-9 JSONL archive.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "results" / "release_repair_newds_rel1e9.csv"
DEFAULT_JSONL = HERE / "results" / "radial_repair_newds_rel1e9.jsonl"
DEFAULT_OUT = HERE / "results" / "release_repair_newds_rel1e9_summary.csv"

DATASETS = ("nltcs", "salary", "titanic")
EPSILONS = (0.1, 1.0, 4.0)


def read_csv(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in list(row.items()):
            if key in {
                "dataset", "clip_status", "release_failure_reasons",
            }:
                continue
            if value == "":
                row[key] = None
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def compute_ci(delta):
    n = len(delta)
    mean = float(np.mean(delta))
    sd = float(np.std(delta, ddof=1))
    tcrit = 2.262 if n == 10 else 1.96
    half = tcrit * sd / np.sqrt(n)

    rng = np.random.default_rng(0)
    boot = np.array([
        delta[rng.integers(0, n, n)].mean() for _ in range(5000)
    ])
    low, high = np.percentile(boot, [2.5, 97.5])
    return mean, mean - half, mean + half, float(low), float(high)


def summarize(rows, frozen):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["epsilon"])].append(row)

    frozen_by_key = {
        (r["dataset"], float(r["epsilon"]), int(r["seed"])): r
        for r in frozen
    }
    max_frozen_solver_l1_diff = 0.0
    max_frozen_total_diff = 0.0
    iteration_mismatches = 0
    missing_frozen = 0

    out = []
    for dataset in DATASETS:
        for epsilon in EPSILONS:
            runs = sorted(
                groups[(dataset, epsilon)], key=lambda r: int(r["seed"])
            )
            if len(runs) != 10:
                raise ValueError(
                    f"{dataset} eps={epsilon}: expected 10 rows, got {len(runs)}"
                )

            for row in runs:
                key = (dataset, epsilon, int(row["seed"]))
                ref = frozen_by_key.get(key)
                if ref is None:
                    missing_frozen += 1
                    continue
                ref_l1 = float(ref["methods"]["FTJMP"]["mean_l1"])
                max_frozen_solver_l1_diff = max(
                    max_frozen_solver_l1_diff,
                    abs(ref_l1 - row["mean_l1_solver"]),
                )
                max_frozen_total_diff = max(
                    max_frozen_total_diff,
                    abs(float(ref["T"]) - float(row["T"])),
                )
                if int(ref["methods"]["FTJMP"]["iterations"]) != int(
                    row["iterations"]
                ):
                    iteration_mismatches += 1

            release_delta = np.array([
                r["mean_l1_release"] - r["mean_l1_simplex"] for r in runs
            ])
            solver_delta = np.array([
                r["mean_l1_solver"] - r["mean_l1_simplex"] for r in runs
            ])
            release_radial_delta = np.array([
                r["mean_l1_release"] - r["mean_l1_radial"] for r in runs
            ])
            (
                release_mean_delta,
                t_low,
                t_high,
                boot_low,
                boot_high,
            ) = compute_ci(release_delta)

            out.append({
                "dataset": dataset,
                "epsilon": epsilon,
                "n_seeds": len(runs),
                "mean_l1_solver": float(np.mean([
                    r["mean_l1_solver"] for r in runs
                ])),
                "mean_l1_release": float(np.mean([
                    r["mean_l1_release"] for r in runs
                ])),
                "mean_l1_simplex": float(np.mean([
                    r["mean_l1_simplex"] for r in runs
                ])),
                "mean_l1_radial": float(np.mean([
                    r["mean_l1_radial"] for r in runs
                ])),
                "max_abs_utility_l1_change": max(
                    abs(r["utility_l1_delta_release_minus_solver"])
                    for r in runs
                ),
                "max_mean_movement_l1": max(
                    r["movement_mean_l1_over_n"] for r in runs
                ),
                "max_table_movement_l1": max(
                    r["movement_max_table_l1_over_n"] for r in runs
                ),
                "max_overlap_release": max(
                    r["overlap_release"] for r in runs
                ),
                "max_total_error_release": max(
                    r["total_error_release"] for r in runs
                ),
                "max_total_error_rel": max(
                    r["total_error_rel"] for r in runs
                ),
                "min_cell_release": min(r["min_release"] for r in runs),
                "max_negative_cells_release": max(
                    r["negative_cells_release"] for r in runs
                ),
                "min_nonnegative_cell_ratio": min(
                    r["nonnegative_cell_ratio_release"] for r in runs
                ),
                "release_accepted_count": sum(
                    str(r["release_accepted"]) in {"True", "true", "1", "1.0"}
                    for r in runs
                ),
                "solver_simplex_wins": sum(
                    int(r["solver_beats_simplex"]) for r in runs
                ),
                "release_simplex_wins": sum(
                    int(r["release_beats_simplex"]) for r in runs
                ),
                "simplex_direction_changes": sum(
                    int(r["simplex_win_direction_changed"]) for r in runs
                ),
                "release_radial_wins": sum(
                    int(r["release_beats_radial"]) for r in runs
                ),
                "radial_direction_changes": sum(
                    int(r["radial_win_direction_changed"]) for r in runs
                ),
                "release_mean_minus_simplex": release_mean_delta,
                "release_t_low": t_low,
                "release_t_high": t_high,
                "release_boot_low": boot_low,
                "release_boot_high": boot_high,
                "solver_mean_minus_simplex": float(solver_delta.mean()),
                "release_mean_minus_radial": float(
                    release_radial_delta.mean()
                ),
            })

    provenance = {
        "rows": len(rows),
        "missing_frozen_matches": missing_frozen,
        "max_frozen_solver_l1_diff": max_frozen_solver_l1_diff,
        "max_frozen_total_diff": max_frozen_total_diff,
        "iteration_mismatches": iteration_mismatches,
        "all_release_gates_passed": all(
            str(r["release_accepted"]) in {"True", "true", "1", "1.0"}
            for r in rows
        ),
        "global_max_abs_utility_l1_change": max(
            abs(r["utility_l1_delta_release_minus_solver"]) for r in rows
        ),
        "global_max_table_movement_l1": max(
            r["movement_max_table_l1_over_n"] for r in rows
        ),
        "global_max_overlap_release": max(
            r["overlap_release"] for r in rows
        ),
        "global_max_total_error_release": max(
            r["total_error_release"] for r in rows
        ),
    }
    return out, provenance


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = read_csv(args.input)
    frozen = [
        json.loads(line)
        for line in args.frozen.read_text().splitlines() if line.strip()
    ]
    summary, provenance = summarize(rows, frozen)
    write_csv(args.output, summary)

    print(json.dumps(provenance, indent=2))
    for row in summary:
        print(
            f"{row['dataset']:7s} eps={row['epsilon']:<3} "
            f"max|dL1|={row['max_abs_utility_l1_change']:.3e} "
            f"ov={row['max_overlap_release']:.2e} "
            f"tot={row['max_total_error_release']:.2e} "
            f"wins={row['release_simplex_wins']}/10 "
            f"changes={row['simplex_direction_changes']}"
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
