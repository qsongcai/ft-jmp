"""Recompute paired NewDS utility and overlap summaries from one archive.

The source of truth is ``radial_repair_newds_rel1e9.jsonl``.  Every seed has
one equal-table mean L1 value, and paired differences are computed before
rounding.  The script also checks the algebraic identity between the mean
paired difference and the difference of marginal method means.

If the original paired pickle is available, it is used only as a provenance
cross-check for n, T, seeds, and numerical closeness.  It is not used to fill
the output tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_JSONL = HERE / "results" / "radial_repair_newds_rel1e9.jsonl"
DEFAULT_REFERENCE_PKL = ROOT / "results" / "newds_results_all.pkl"
DEFAULT_PAIRED_CSV = HERE / "results" / "paired_utility_rel1e9_summary.csv"
DEFAULT_MEANS_CSV = HERE / "results" / "radial_newds_rel1e9_method_means.csv"

DATASETS = ("nltcs", "salary", "titanic")
EPSILONS = (0.1, 1.0, 4.0)
METHODS = ("IVW_affine", "simplex", "radial_uniform_mix", "FTJMP")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path):
    records = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("solver_rel") != 1e-9:
                raise ValueError(
                    f"{path}:{line_number}: expected solver_rel=1e-9, "
                    f"got {row.get('solver_rel')}"
                )
            for method in METHODS:
                if method not in row["methods"]:
                    raise ValueError(
                        f"{path}:{line_number}: missing method {method}"
                    )
            records.append(row)
    return records


def load_reference(path: Path | None):
    if path is None or not path.exists():
        return None
    with path.open("rb") as handle:
        records = pickle.load(handle)
    return {
        (r["name"], str(r["epsilon"]), int(r["seed"])): r
        for r in records
    }


def format_decimal(value: float, digits: int = 5, sign: bool = False) -> str:
    prefix = "+" if sign and value >= 0 else ""
    return prefix + f"{value:.{digits}f}"


def format_scientific(value: float, mantissa_digits: int = 2) -> str:
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{mantissa_digits}e}".split("e")
    exponent = int(exponent)
    return f"{mantissa}\\times10^{{{exponent}}}"


def format_table_value(value: float, sign: bool = False) -> str:
    if abs(value) >= 1e-3:
        return format_decimal(value, digits=5, sign=sign)
    return ("$" if not sign else "$") + format_scientific(value) + "$"


def interval_text(low: float, high: float) -> str:
    if max(abs(low), abs(high)) >= 1e-4:
        return f"[{format_decimal(low)}, {format_decimal(high)}]"
    return f"$[{format_scientific(low)}, {format_scientific(high)}]$"


def summarize(records, reference):
    groups = defaultdict(list)
    for row in records:
        groups[(row["dataset"], float(row["epsilon"]))].append(row)

    paired_rows = []
    mean_rows = []
    max_reference_l1_diff = 0.0
    reference_checked = 0

    for dataset in DATASETS:
        for epsilon in EPSILONS:
            key = (dataset, epsilon)
            runs = sorted(groups[key], key=lambda r: int(r["seed"]))
            if len(runs) != 10:
                raise ValueError(
                    f"{dataset} eps={epsilon}: expected 10 seeds, got {len(runs)}"
                )
            seeds = [int(r["seed"]) for r in runs]
            if seeds != list(range(1001, 1011)):
                raise ValueError(f"{dataset} eps={epsilon}: unexpected seeds {seeds}")

            ft = np.array([
                r["methods"]["FTJMP"]["mean_l1"] for r in runs
            ], dtype=float)
            simplex = np.array([
                r["methods"]["simplex"]["mean_l1"] for r in runs
            ], dtype=float)
            radial = np.array([
                r["methods"]["radial_uniform_mix"]["mean_l1"] for r in runs
            ], dtype=float)
            delta = ft - simplex

            mean_ft = float(ft.mean())
            mean_simplex = float(simplex.mean())
            mean_delta = float(delta.mean())
            marginal_delta = mean_ft - mean_simplex
            identity_residual = abs(mean_delta - marginal_delta)
            if identity_residual > 1e-13:
                raise AssertionError(
                    f"mean identity failed for {key}: "
                    f"{mean_delta} vs {marginal_delta}, "
                    f"residual={identity_residual}"
                )

            n = len(delta)
            sd = float(delta.std(ddof=1))
            t_critical = 2.262 if n == 10 else 1.96
            t_low = mean_delta - t_critical * sd / np.sqrt(n)
            t_high = mean_delta + t_critical * sd / np.sqrt(n)

            rng = np.random.default_rng(0)
            boot_means = np.array([
                delta[rng.integers(0, n, n)].mean()
                for _ in range(5000)
            ])
            boot_low, boot_high = np.percentile(boot_means, [2.5, 97.5])

            overlap = {}
            if abs(epsilon - 0.1) < 1e-12:
                for method in METHODS:
                    overlap[method] = max(
                        float(r["methods"][method]["overlap_max"])
                        for r in runs
                    )

            if reference is not None:
                for r in runs:
                    ref_key = (dataset, str(epsilon), int(r["seed"]))
                    ref = reference[ref_key]
                    total_scale = max(1.0, abs(ref["T"]), abs(r["T"]))
                    if (
                        ref["n"] != r["n"]
                        or abs(ref["T"] - r["T"]) > 1e-10 * total_scale
                    ):
                        raise AssertionError(
                            f"transcript provenance mismatch at {ref_key}: "
                            f"n/T changed"
                        )
                    for json_method, pkl_method in (
                        ("IVW_affine", "IVW"),
                        ("simplex", "SIMPLEX"),
                        ("FTJMP", "FTJMP"),
                    ):
                        ref_value = float(
                            ref["utility"][pkl_method]["mean_l1"]
                        )
                        new_value = float(
                            r["methods"][json_method]["mean_l1"]
                        )
                        max_reference_l1_diff = max(
                            max_reference_l1_diff,
                            abs(ref_value - new_value),
                        )
                    reference_checked += 1

            paired_rows.append({
                "dataset": dataset,
                "epsilon": epsilon,
                "n": n,
                "mean_ft_l1": mean_ft,
                "mean_simplex_l1": mean_simplex,
                "mean_radial_l1": float(radial.mean()),
                "mean_delta": mean_delta,
                "marginal_mean_delta": marginal_delta,
                "mean_identity_abs_residual": identity_residual,
                "t_low": float(t_low),
                "t_high": float(t_high),
                "bootstrap_low": float(boot_low),
                "bootstrap_high": float(boot_high),
                "ft_wins": int(np.sum(delta < 0)),
                "radial_ft_wins": int(np.sum(ft < radial)),
                "radial_ft_ties": int(np.sum(ft == radial)),
                "ivw_overlap_max_eps01": overlap.get("IVW_affine", ""),
                "simplex_overlap_max_eps01": overlap.get("simplex", ""),
                "ft_overlap_max_eps01": overlap.get("FTJMP", ""),
                "table4_mean": format_table_value(mean_delta, sign=True),
                "table4_t_ci": interval_text(t_low, t_high),
                "table4_boot_ci": interval_text(boot_low, boot_high),
            })

            for method in METHODS:
                values = [
                    float(r["methods"][method]["mean_l1"]) for r in runs
                ]
                mean_rows.append({
                    "dataset": dataset,
                    "epsilon": epsilon,
                    "method": method,
                    "n": n,
                    "mean_l1": sum(values) / n,
                    "median_l1": float(np.median(values)),
                    "max_overlap": max(
                        float(r["methods"][method]["overlap_max"])
                        for r in runs
                    ),
                })

    provenance = {
        "reference_records_checked": reference_checked,
        "max_abs_mean_l1_diff_vs_original_pkl": max_reference_l1_diff,
    }
    return paired_rows, mean_rows, provenance


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_tex_rows(paired_rows):
    print("\nTable 4 rows:\n")
    for r in paired_rows:
        epsilon = "1" if abs(r["epsilon"] - 1.0) < 1e-12 else str(r["epsilon"])
        print(
            f"{r['dataset'].capitalize()} & {epsilon} & "
            f"{r['table4_mean']} & {r['table4_t_ci']} & "
            f"{r['table4_boot_ci']} & {r['ft_wins']}/10 \\\\"
        )

    print("\nTable 5 NewDS means and overlaps:\n")
    for r in paired_rows:
        if r["epsilon"] not in (0.1, 1.0):
            continue
        print(
            r["dataset"], r["epsilon"],
            f"simplex={r['mean_simplex_l1']:.4f}",
            f"radial={r['mean_radial_l1']:.4f}",
            f"ft={r['mean_ft_l1']:.4f}",
            f"simplex_ov={r['simplex_overlap_max_eps01']:.4g}"
            if r["simplex_overlap_max_eps01"] != "" else "",
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--reference-pkl", type=Path, default=DEFAULT_REFERENCE_PKL)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--paired-csv", type=Path, default=DEFAULT_PAIRED_CSV)
    parser.add_argument("--means-csv", type=Path, default=DEFAULT_MEANS_CSV)
    args = parser.parse_args()

    records = load_jsonl(args.jsonl)
    reference = None if args.no_reference else load_reference(args.reference_pkl)
    paired_rows, mean_rows, provenance = summarize(records, reference)

    write_csv(args.paired_csv, paired_rows)
    write_csv(args.means_csv, mean_rows)

    print(f"source: {args.jsonl}")
    print(f"sha256: {sha256_file(args.jsonl)}")
    print(f"records: {len(records)}")
    if reference is not None:
        print(
            "reference pkl checked: "
            f"{provenance['reference_records_checked']} keys; "
            "max abs mean L1 difference = "
            f"{provenance['max_abs_mean_l1_diff_vs_original_pkl']:.3e}"
        )
    print(f"wrote {args.paired_csv}")
    print(f"wrote {args.means_csv}")
    print_tex_rows(paired_rows)


if __name__ == "__main__":
    main()
