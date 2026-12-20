"""Summarize Loans T3+ and segment-certificate JSON records.

The input directory contains ``t3plus_loans_K<K>.json`` files produced by
``t3plus_loans.py``.  This script only aggregates recorded quantities and
checks the two algebraic identities used by the segment certificate.  It does
not rerun a solver.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=HERE / "results" / "t3plus_segment_20261220",
    )
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    paths = sorted(
        args.input_dir.glob("t3plus_loans_K*.json"),
        key=lambda p: int(p.stem.rsplit("K", 1)[1]),
    )
    if not paths:
        raise SystemExit(f"No t3plus_loans_K*.json files in {args.input_dir}")

    fields = [
        "K",
        "total_cells",
        "iters",
        "solve_s",
        "rho_segment",
        "a_repair",
        "b_reported",
        "C",
        "C_current",
        "C_seg",
        "G_seg",
        "C_best_diagnostic",
        "Cseg_over_C",
        "Gseg_over_C",
        "Cseg_over_T",
        "Cseg_over_normz",
        "delta_rec",
        "quadratic_identity_residual",
        "denominator_identity_residual",
        "min_dominance_gap",
        "b_clipped",
    ]

    rows = []
    for path in paths:
        d = json.loads(path.read_text())
        c = float(d["C"])
        c_seg = float(d["C_seg"])
        g_seg = float(d["G_seg"])
        a = float(d.get("a_repair", 0.0))
        b = float(d.get("b_reported", 0.0))
        rho = float(d.get("rho_segment", d.get("rho_eta", 0.0)))
        h = float(d.get("h_uniform_distance", 0.0))
        quadratic_residual = c_seg * c_seg - a * c_seg - b
        denominator_rhs = (
            rho / (2.0 + rho) * (c_seg - h) ** 2
        )
        denominator_residual = (c * c - c_seg * c_seg) - denominator_rhs
        dominance_gaps = [c - c_seg, g_seg - c_seg]
        if "C_current" in d:
            dominance_gaps.append(float(d["C_current"]) - c_seg)

        rows.append({
            "K": d["K"],
            "total_cells": d["total_cells"],
            "iters": d["iters"],
            "solve_s": d.get("solve_s", ""),
            "rho_segment": rho,
            "a_repair": a,
            "b_reported": b,
            "C": c,
            "C_current": d.get("C_current", c),
            "C_seg": c_seg,
            "G_seg": g_seg,
            "C_best_diagnostic": d.get("C_best_diagnostic", ""),
            "Cseg_over_C": c_seg / c if c > 0 else "",
            "Gseg_over_C": g_seg / c if c > 0 else "",
            "Cseg_over_T": c_seg / float(d["T"]),
            "Cseg_over_normz": (
                c_seg / float(d["norm_z"]) if d.get("norm_z") else ""
            ),
            "delta_rec": d.get("delta_rec", ""),
            "quadratic_identity_residual": quadratic_residual,
            "denominator_identity_residual": denominator_residual,
            "min_dominance_gap": min(dominance_gaps),
            "b_clipped": d.get("b_clipped", ""),
        })

    output_csv = args.output_csv or args.input_dir / "segment_summary.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {output_csv}")
    for r in rows:
        print(
            f"K={r['K']:5d} C={r['C']:.6g} C_seg={r['C_seg']:.6g} "
            f"G_seg={r['G_seg']:.6g} "
            f"quad_res={r['quadratic_identity_residual']:.2e} "
            f"den_res={r['denominator_identity_residual']:.2e} "
            f"min_gap={r['min_dominance_gap']:.2e}"
        )


if __name__ == "__main__":
    main()
