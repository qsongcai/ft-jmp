"""Summarize release-ready radial mixing audits.

Reads release_repair_adult.csv and release_repair_loans.csv and writes one
row per dataset/budget/K.  All values are descriptive seed aggregates.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def fnum(x):
    return float(x) if x not in ("", None) else float("nan")


def row_number(row, key, default=float("nan")):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else default


def agg(rows, key):
    vals = [fnum(r[key]) for r in rows]
    return sum(vals) / len(vals), min(vals), max(vals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adult-csv", default=RESULTS / "release_repair_adult.csv"
    )
    parser.add_argument(
        "--loans-csv", default=RESULTS / "release_repair_loans.csv"
    )
    parser.add_argument(
        "--output", default=RESULTS / "release_repair_summary.csv"
    )
    args = parser.parse_args()

    paths = [Path(args.adult_csv), Path(args.loans_csv)]
    groups = defaultdict(list)
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                key = (
                    row["dataset"], row["epsilon"],
                    row["K"] if row["K"] else "-",
                )
                groups[key].append(row)

    out_fields = [
        "dataset", "epsilon", "K", "n", "rho_mean", "rho_max",
        "lambda_mean", "min_before_worst", "post_mix_violation_max",
        "overlap_before_max", "overlap_after_max",
        "total_error_after_max", "relative_displacement_mean",
        "relative_displacement_max", "l1_before_mean",
        "l1_release_mean", "l1_delta_mean", "l1_delta_max_abs",
        "clip_negative_mass_max", "clip_correction_l2_max",
        "clip_statuses", "repair_s_max", "cond_solver_mean",
        "cond_release_mean",
        "cond_delta_mean", "invalid_solver_mean",
        "invalid_release_max",
    ]
    out_rows = []

    def sort_key(item):
        (dataset, eps, K), _ = item
        k_num = int(K) if K not in ("", "-") else -1
        return dataset, float(eps), k_num

    for (dataset, eps, K), rows in sorted(groups.items(), key=sort_key):
        n = len(rows)
        rho_mean, _, rho_max = agg(rows, "rho_eta")
        lam_mean, _, _ = agg(rows, "lambda_mix")
        _, min_before_worst, _ = agg(rows, "min_before")
        post_violations = [
            max(0.0, -fnum(r["min_after"])) for r in rows
        ]
        _, _, overlap_before_max = agg(rows, "overlap_before")
        _, _, overlap_after_max = agg(rows, "overlap_after")
        _, _, total_after_max = agg(rows, "total_error_after")
        rel_mean, _, rel_max = agg(rows, "relative_displacement")
        l1_before_mean, _, _ = agg(rows, "mean_l1_before")
        l1_release_mean, _, _ = agg(rows, "mean_l1_release")
        l1_delta_mean, l1_delta_min, l1_delta_max = agg(
            rows, "mean_l1_delta"
        )
        clip_mass = [row_number(r, "clip_negative_mass", 0.0) for r in rows]
        clip_correction = [
            row_number(r, "clip_correction_l2", 0.0) for r in rows
        ]
        clip_statuses = sorted({
            r.get("clip_status", "not_recorded") or "not_recorded"
            for r in rows
        })
        _, _, repair_max = agg(rows, "repair_s")

        row = {
            "dataset": dataset,
            "epsilon": eps,
            "K": K,
            "n": n,
            "rho_mean": rho_mean,
            "rho_max": rho_max,
            "lambda_mean": lam_mean,
            "min_before_worst": min_before_worst,
            "post_mix_violation_max": max(post_violations),
            "overlap_before_max": overlap_before_max,
            "overlap_after_max": overlap_after_max,
            "total_error_after_max": total_after_max,
            "relative_displacement_mean": rel_mean,
            "relative_displacement_max": rel_max,
            "l1_before_mean": l1_before_mean,
            "l1_release_mean": l1_release_mean,
            "l1_delta_mean": l1_delta_mean,
            "l1_delta_max_abs": max(abs(l1_delta_min), abs(l1_delta_max)),
            "clip_negative_mass_max": max(clip_mass),
            "clip_correction_l2_max": max(clip_correction),
            "clip_statuses": ";".join(clip_statuses),
            "repair_s_max": repair_max,
            "cond_solver_mean": "",
            "cond_release_mean": "",
            "cond_delta_mean": "",
            "invalid_solver_mean": "",
            "invalid_release_max": "",
        }

        if dataset == "adult":
            solver_mean, _, _ = agg(rows, "cond_tv_solver")
            release_mean, _, _ = agg(rows, "cond_tv_release")
            deltas = [
                fnum(r["cond_tv_release"]) - fnum(r["cond_tv_solver"])
                for r in rows
            ]
            invalid_mean, _, _ = agg(rows, "cond_invalid_solver")
            _, _, invalid_release_max = agg(
                rows, "cond_invalid_release"
            )
            row.update({
                "cond_solver_mean": solver_mean,
                "cond_release_mean": release_mean,
                "cond_delta_mean": sum(deltas) / len(deltas),
                "invalid_solver_mean": invalid_mean,
                "invalid_release_max": invalid_release_max,
            })

        out_rows.append(row)

    out_csv = Path(args.output)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"wrote {out_csv}")
    for r in out_rows:
        print(
            r["dataset"], r["epsilon"], r["K"],
            f"rho_max={r['rho_max']:.3e}",
            f"neg={r['min_before_worst']:.3e}",
            f"postviol={r['post_mix_violation_max']:.2e}",
            f"ov={r['overlap_after_max']:.2e}",
            f"relD={r['relative_displacement_max']:.3e}",
            f"dL1={r['l1_delta_mean']:.3e}",
            f"repair={r['repair_s_max']:.4f}s",
        )


if __name__ == "__main__":
    main()
