"""Summarize paired uniform-mixing radial repair experiments.

Inputs are the per-run files produced by radial_repair_{newds,adult,loans}.py.
The output uses seed-level means for method metrics and medians for the
nonnegative objective ratio, which is unstable when the FT-JMP denominator is
near zero.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

METHOD_ORDER = ["IVW_affine", "simplex", "radial_uniform_mix", "FTJMP"]
METHOD_ALIASES = {
    "ivw": "IVW_affine",
    "radial": "radial_uniform_mix",
    "ftjmp": "FTJMP",
}


def fnum(value):
    if value in (None, ""):
        return None
    return float(value)


def blank_none(row, keys):
    return {key: fnum(row.get(key)) for key in keys}


def add_method(groups, dataset, epsilon, size, seed, method, metrics):
    key = (dataset, str(epsilon), str(size or ""), method)
    groups[key].append({"seed": seed, **metrics})


def load_newds(groups, radial_pairs, path=None):
    path = Path(path) if path is not None else RESULTS / "radial_repair_newds.jsonl"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for method, metrics in row["methods"].items():
            add_method(
                groups, row["dataset"], row["epsilon"], "", row["seed"],
                method,
                {
                    "mean_l1": metrics["mean_l1"],
                    "mean_l2": metrics["mean_l2"],
                    "overlap_max": metrics["overlap_max"],
                    "objective_over_n2": metrics["objective_over_n2"],
                    "runtime_s": metrics.get("runtime_s"),
                    "rho": metrics.get("rho_after_affine"),
                },
            )
        radial_pairs.append({
            "dataset": row["dataset"],
            "epsilon": row["epsilon"],
            "size": "",
            "seed": row["seed"],
            "radial_l1": row["methods"]["radial_uniform_mix"]["mean_l1"],
            "ft_l1": row["methods"]["FTJMP"]["mean_l1"],
            "radial_obj": row["methods"]["radial_uniform_mix"]["objective_over_n2"],
            "ft_obj": row["methods"]["FTJMP"]["objective_over_n2"],
            "rho": row["methods"]["radial_uniform_mix"].get("rho_after_affine"),
            "distance": row["radial_to_ft_distance_over_n"],
            "excess": (
                row["radial_minus_ft_objective_over_n2"]
                - row["radial_to_ft_distance_over_n"] ** 2
            ),
        })


def load_flat(path, dataset, size_field):
    path = Path(path)
    if not path.is_absolute():
        path = RESULTS / path
    if not path.exists():
        return [], []
    groups = []
    pairs = []
    by_run = defaultdict(dict)
    for row in csv.DictReader(path.open()):
        method = METHOD_ALIASES.get(row["method"], row["method"])
        size = row.get(size_field, "") if size_field else ""
        key = (row.get("epsilon", ""), size, int(row["seed"]))
        metrics = {
            "mean_l1": fnum(row["mean_l1"]),
            "mean_l2": fnum(row["mean_l2"]),
            "overlap_max": fnum(row["overlap_max"]),
            "objective_over_n2": fnum(row["objective_over_n2"]),
            "runtime_s": fnum(row.get("runtime_s")),
            "rho": fnum(row.get("rho_after_affine")),
        }
        groups.append((dataset, *key[:2], row["seed"], method, metrics))
        by_run[key][method] = row
    for (epsilon, size, seed), methods in by_run.items():
        if "radial_uniform_mix" not in methods or "FTJMP" not in methods:
            continue
        rad = methods["radial_uniform_mix"]
        ft = methods["FTJMP"]
        pairs.append({
            "dataset": dataset,
            "epsilon": epsilon,
            "size": size,
            "seed": seed,
            "radial_l1": float(rad["mean_l1"]),
            "ft_l1": float(ft["mean_l1"]),
            "radial_obj": float(rad["objective_over_n2"]),
            "ft_obj": float(ft["objective_over_n2"]),
            "rho": fnum(rad.get("rho_after_affine")),
            "distance": fnum(rad.get("radial_ft_distance_over_n")),
            "excess": fnum(rad.get("geom_excess_over_n2")),
        })
    return groups, pairs


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--newds-jsonl", default=RESULTS / "radial_repair_newds.jsonl"
    )
    parser.add_argument(
        "--adult-csv", default=RESULTS / "radial_repair_adult.csv"
    )
    parser.add_argument(
        "--loans-csv", default=RESULTS / "radial_repair_loans.csv"
    )
    parser.add_argument(
        "--output-summary", default=RESULTS / "radial_repair_summary.csv"
    )
    parser.add_argument(
        "--output-paired",
        default=RESULTS / "radial_repair_paired_summary.csv",
    )
    parser.add_argument(
        "--output-tex", default=RESULTS / "radial_repair_method_table.tex"
    )
    args = parser.parse_args()

    grouped = defaultdict(list)
    pairs = []
    load_newds(grouped, pairs, args.newds_jsonl)

    flat_groups, adult_pairs = load_flat(
        args.adult_csv, "Adult-56", ""
    )
    for dataset, eps, size, seed, method, metrics in flat_groups:
        add_method(grouped, dataset, eps, size, seed, method, metrics)
    pairs.extend(adult_pairs)

    flat_groups, loans_pairs = load_flat(
        args.loans_csv, "Loans", "K"
    )
    for dataset, eps, size, seed, method, metrics in flat_groups:
        add_method(grouped, dataset, eps, size, seed, method, metrics)
    pairs.extend(loans_pairs)

    summary_path = Path(args.output_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset", "epsilon", "size", "method", "n",
        "mean_l1", "mean_l2", "max_overlap", "mean_objective_over_n2",
        "mean_runtime_s", "median_rho", "max_rho",
    ]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key in sorted(grouped):
            dataset, eps, size, method = key
            rows = grouped[key]
            rhos = [r["rho"] for r in rows if r.get("rho") is not None]
            writer.writerow({
                "dataset": dataset,
                "epsilon": eps,
                "size": size,
                "method": method,
                "n": len(rows),
                "mean_l1": mean([r["mean_l1"] for r in rows]),
                "mean_l2": mean([r["mean_l2"] for r in rows]),
                "max_overlap": max(r["overlap_max"] for r in rows),
                "mean_objective_over_n2": mean(
                    [r["objective_over_n2"] for r in rows]
                ),
                "mean_runtime_s": mean([r["runtime_s"] for r in rows]),
                "median_rho": st.median(rhos) if rhos else "",
                "max_rho": max(rhos) if rhos else "",
            })

    pair_path = Path(args.output_paired)
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    pair_fields = [
        "dataset", "epsilon", "size", "n", "ft_l1_wins",
        "mean_ft_minus_radial_l1", "median_radial_over_ft_objective",
        "amplification_ratio_n", "amplification_status",
        "median_ft_over_radial_objective", "retained_ratio_n",
        "radial_zero_denominator_ties", "retained_status",
        "min_geom_excess", "median_geom_excess",
        "median_radial_ft_distance_over_n",
    ]
    pair_groups = defaultdict(list)
    for row in pairs:
        pair_groups[(
            row["dataset"], str(row["epsilon"]), str(row["size"])
        )].append(row)
    with pair_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pair_fields)
        writer.writeheader()
        for key in sorted(pair_groups):
            rows = pair_groups[key]
            amplification = []
            retained = []
            radial_zero_ties = 0
            for row in rows:
                # The NewDS JSONL does not store ||q||^2, so its legacy
                # amplification diagnostic uses an absolute normalized floor.
                # Adult/Loans used a relative q-norm threshold in their own
                # scripts; all non-floor groups here are far above either cut.
                ft_floor = 1e-10 if row["dataset"] in {"nltcs", "salary", "titanic"} else 1e-12
                if row["ft_obj"] > ft_floor and row["ft_obj"] > 0:
                    amplification.append(row["radial_obj"] / row["ft_obj"])

                # Requested ratio has the radial objective in its denominator.
                # Exact affine-feasible transcripts produce machine-zero
                # radial objectives and are reported as ties, not 0/0 ratios.
                if row["radial_obj"] <= 1e-20:
                    radial_zero_ties += 1
                elif row["ft_obj"] >= 0:
                    retained.append(row["ft_obj"] / row["radial_obj"])

            excess = [r["excess"] for r in rows if r["excess"] is not None]
            distances = [r["distance"] for r in rows if r["distance"] is not None]
            majority = (len(rows) + 1) // 2
            amp_status = "reported" if len(amplification) >= majority else (
                "denominator_near_zero_or_mixed"
            )
            retained_status = "reported" if len(retained) >= majority else (
                "zero_denominator_tie_or_mixed"
            )
            writer.writerow({
                "dataset": key[0],
                "epsilon": key[1],
                "size": key[2],
                "n": len(rows),
                "ft_l1_wins": sum(r["ft_l1"] < r["radial_l1"] for r in rows),
                "mean_ft_minus_radial_l1": mean(
                    [r["ft_l1"] - r["radial_l1"] for r in rows]
                ),
                "median_radial_over_ft_objective": (
                    st.median(amplification) if amp_status == "reported" else ""
                ),
                "amplification_ratio_n": len(amplification),
                "amplification_status": amp_status,
                "median_ft_over_radial_objective": (
                    st.median(retained) if retained_status == "reported" else ""
                ),
                "retained_ratio_n": len(retained),
                "radial_zero_denominator_ties": radial_zero_ties,
                "retained_status": retained_status,
                "min_geom_excess": min(excess) if excess else "",
                "median_geom_excess": st.median(excess) if excess else "",
                "median_radial_ft_distance_over_n": (
                    st.median(distances) if distances else ""
                ),
            })

    tex_path = Path(args.output_tex)
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    def tex_num(value, digits=4):
        if value in ("", None):
            return "n/a"
        value = float(value)
        if value == 0.0:
            return "0"
        if 1e-3 <= abs(value) < 1e5:
            return f"{value:.{digits}f}".rstrip("0").rstrip(".")
        mantissa, exponent = f"{value:.2e}".split("e")
        exponent = int(exponent)
        return f"${mantissa}\\times10^{{{exponent}}}$"

    def tex_time(value):
        if value in ("", None):
            return "n/a"
        value = float(value)
        if value >= 100:
            return f"{value:.1f}"
        return f"{value:.3f}".rstrip("0").rstrip(".")

    display_name = {
        "nltcs": "NLTCS",
        "salary": "Salary",
        "titanic": "Titanic",
        "Adult-56": "Adult-56",
        "Loans": "Loans",
    }
    method_name = {
        "IVW_affine": "IVW",
        "simplex": "Simplex",
        "radial_uniform_mix": "Radial",
        "FTJMP": "FT-JMP",
    }
    order = [
        ("nltcs", "0.1", ""), ("nltcs", "1.0", ""), ("nltcs", "4.0", ""),
        ("salary", "0.1", ""), ("salary", "1.0", ""), ("salary", "4.0", ""),
        ("titanic", "0.1", ""), ("titanic", "1.0", ""), ("titanic", "4.0", ""),
        ("Adult-56", "0.1", ""), ("Adult-56", "1.0", ""),
        ("Loans", "0.1", "128"), ("Loans", "0.1", "512"),
    ]
    lines = []
    for dataset, epsilon, size in order:
        label = display_name[dataset]
        if size:
            label += f"-{size}"
        pair = pair_groups.get((dataset, epsilon, size), [])
        pair_row = None
        if pair:
            # Pair summaries are recomputed below from the same rows to avoid
            # relying on CSV string formatting.
            amp, retained, ties = [], [], 0
            for row in pair:
                ft_floor = 1e-10 if dataset in {"nltcs", "salary", "titanic"} else 1e-12
                if row["ft_obj"] > ft_floor:
                    amp.append(row["radial_obj"] / row["ft_obj"])
                if row["radial_obj"] <= 1e-20:
                    ties += 1
                else:
                    retained.append(row["ft_obj"] / row["radial_obj"])
            majority = (len(pair) + 1) // 2
            if len(retained) >= majority:
                retained_text = tex_num(st.median(retained), 3)
            elif ties:
                retained_text = f"{ties}/{len(pair)} tie"
            else:
                retained_text = "n/a"
        else:
            retained_text = "n/a"

        for index, method in enumerate(METHOD_ORDER):
            records = grouped.get((dataset, epsilon, size, method), [])
            rho_text = ""
            ratio_text = ""
            if method == "radial_uniform_mix" and records:
                rhos = [r["rho"] for r in records if r.get("rho") is not None]
                if rhos:
                    rho_text = tex_num(st.median(rhos), 3)
                ratio_text = retained_text
            setting = label if index == 0 else ""
            eps_text = epsilon if index == 0 else ""
            lines.append(
                " & ".join([
                    setting,
                    eps_text,
                    method_name[method],
                    tex_num(mean([r["mean_l1"] for r in records])),
                    tex_num(mean([r["mean_l2"] for r in records])),
                    tex_num(max(
                        (r["overlap_max"] for r in records),
                        default=""
                    )),
                    tex_num(mean([
                        r["objective_over_n2"] for r in records
                    ]), 3),
                    tex_time(mean([r["runtime_s"] for r in records])),
                    rho_text,
                    ratio_text,
                ]) + r" \\"
            )
        lines.append(r"\addlinespace")
    tex_path.write_text("\n".join(lines) + "\n")

    print(summary_path)
    print(pair_path)
    print(tex_path)


if __name__ == "__main__":
    main()
