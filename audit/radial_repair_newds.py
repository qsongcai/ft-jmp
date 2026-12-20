"""Radial repair baseline on NLTCS, Salary, and Titanic paired transcripts.

Every seed regenerates one AIM+GReM IVW transcript and evaluates IVW,
per-table simplex projection, consistency-preserving uniform-mixing radial
repair, and FT-JMP on the same input. Records are appended as JSONL so a long
run can be resumed by skipping completed (dataset, epsilon, seed) keys.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
CHAT_ROOT = HERE.parents[1]
DEFAULT_UPSTREAM = CHAT_ROOT / "tens_daderp"
if DEFAULT_UPSTREAM.exists():
    os.environ.setdefault("AIM_DADERP_PATH", str(DEFAULT_UPSTREAM))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import (  # noqa: E402
    apply_per_table,
    overlap_discrepancies,
    simplex_project,
    utility,
)
from newds_transcript import run_newds  # noqa: E402
from radial_repair_qp import (  # noqa: E402
    affine_project,
    negative_rho,
)

RESULT_JSONL = HERE / "results" / "radial_repair_newds.jsonl"
SUMMARY_CSV = HERE / "results" / "radial_repair_newds_summary.csv"


def overlap_max(tables, cols, n):
    values = overlap_discrepancies(tables, cols, n)
    return float(np.max(values)) if len(values) else 0.0


def table_objective(tables, q, n):
    value = sum(
        float(np.sum((np.asarray(tables[C]) - np.asarray(q[C])) ** 2))
        for C in q
    )
    return {
        "objective_sq": value,
        "objective_over_n2": value / (n * n),
        "half_objective": 0.5 * value,
    }


def feasibility(tables, T):
    min_cell = min(float(np.min(a)) for a in tables.values())
    max_total_error = max(
        abs(float(a.sum()) - T) for a in tables.values()
    )
    return {
        "min_cell": min_cell,
        "max_negative_violation": max(0.0, -min_cell),
        "max_total_error": max_total_error,
    }


def evaluate(name, epsilon, seed, solver_rel=1e-7):
    transcript = run_newds(name, epsilon, seed)
    cols = transcript["cols"]
    domain = transcript["domain"]
    workload = transcript["workload"]
    q = transcript["ivw"]
    true = transcript["true"]
    n = transcript["n"]
    T = transcript["T"]

    solver = FTJMP(cols, domain, workload)
    out = {
        "dataset": name,
        "epsilon": epsilon,
        "seed": seed,
        "n": n,
        "T": T,
        "K": len(workload),
        "methods": {},
    }

    def add(method, tables, runtime, iterations=None, extra=None):
        metric = utility(tables, true, n)
        metric.update(overlap_max=overlap_max(tables, cols, n))
        metric.update(table_objective(tables, q, n))
        metric.update(feasibility(tables, T))
        metric["runtime_s"] = float(runtime)
        metric["iterations"] = iterations
        if extra:
            metric.update(extra)
        out["methods"][method] = metric

    t0 = time.perf_counter()
    q_affine = affine_project(solver, q, T)
    affine_time = time.perf_counter() - t0
    add("IVW_affine", q_affine, affine_time,
        extra={"note": "matrix-free affine projection of released IVW"})

    t0 = time.perf_counter()
    simplex = apply_per_table(q, lambda a: simplex_project(a, T))
    simplex_time = time.perf_counter() - t0
    add("simplex", simplex, simplex_time)

    t0 = time.perf_counter()
    z0 = affine_project(solver, q, T)
    rho = negative_rho(z0, workload, T)
    uniform = {
        C: np.full_like(z0[C], T / z0[C].size, dtype=float)
        for C in workload
    }
    radial = {
        C: (z0[C] + rho * uniform[C]) / (1.0 + rho)
        for C in workload
    }
    radial_time = time.perf_counter() - t0
    radial_distance_to_affine = float(
        rho / (1.0 + rho)
        * np.sqrt(sum(float(np.sum((z0[C] - uniform[C]) ** 2))
                      for C in workload))
    )
    add(
        "radial_uniform_mix",
        radial,
        radial_time,
        extra={
            "rho_after_affine": rho,
            "repair_displacement": radial_distance_to_affine,
        },
    )

    t0 = time.perf_counter()
    ft_tables, iterations = solver.solve(q, T, rel=solver_rel)
    ft_time = time.perf_counter() - t0
    add(
        "FTJMP",
        ft_tables,
        ft_time,
        iterations=int(iterations),
        extra={"solver_rel": solver_rel},
    )

    radial_to_ft_sq = sum(
        float(np.sum((radial[C] - ft_tables[C]) ** 2)) for C in workload
    )
    out["radial_to_ft_distance_over_n"] = np.sqrt(radial_to_ft_sq) / n
    out["radial_minus_ft_objective_over_n2"] = (
        out["methods"]["radial_uniform_mix"]["objective_over_n2"]
        - out["methods"]["FTJMP"]["objective_over_n2"]
    )
    return out


def completed_keys(path):
    keys = set()
    if not path.exists():
        return keys
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((r["dataset"], r["epsilon"], r["seed"]))
    return keys


def summarize(records, summary_csv=SUMMARY_CSV):
    import pandas as pd

    summary_csv = Path(summary_csv)
    rows = []
    for r in records:
        for method, m in r["methods"].items():
            rows.append({
                "dataset": r["dataset"],
                "epsilon": r["epsilon"],
                "seed": r["seed"],
                "method": method,
                **m,
            })
    df = pd.DataFrame(rows)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_csv, index=False)

    paired = []
    keys = ["dataset", "epsilon", "seed"]
    wide = df.pivot_table(index=keys, columns="method",
                         values=["mean_l1", "mean_l2", "overlap_max",
                                 "objective_over_n2", "runtime_s"])
    for (dataset, eps), g in df.groupby(["dataset", "epsilon"]):
        seeds = sorted(g["seed"].unique())
        for baseline in ["simplex", "radial_uniform_mix"]:
            delta_l1, delta_l2, delta_obj = [], [], []
            for seed in seeds:
                ft = g[(g.seed == seed) & (g.method == "FTJMP")].iloc[0]
                base = g[(g.seed == seed) & (g.method == baseline)].iloc[0]
                delta_l1.append(ft.mean_l1 - base.mean_l1)
                delta_l2.append(ft.mean_l2 - base.mean_l2)
                delta_obj.append(
                    ft.objective_over_n2 - base.objective_over_n2
                )
            n = len(seeds)
            paired.append({
                "dataset": dataset,
                "epsilon": eps,
                "baseline": baseline,
                "n": n,
                "l1_delta_ft_minus_base_mean": float(np.mean(delta_l1)),
                "l2_delta_ft_minus_base_mean": float(np.mean(delta_l2)),
                "objective_delta_ft_minus_base_mean": float(np.mean(delta_obj)),
                "ft_l1_wins": int(np.sum(np.array(delta_l1) < 0)),
                "ft_l2_wins": int(np.sum(np.array(delta_l2) < 0)),
            })
    paired_path = (
        SUMMARY_CSV.with_name("radial_repair_newds_paired.csv")
        if summary_csv == SUMMARY_CSV
        else summary_csv.with_name(summary_csv.stem + "_paired.csv")
    )
    pd.DataFrame(paired).to_csv(paired_path, index=False)
    return df, paired_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["nltcs", "salary", "titanic"])
    parser.add_argument("--epsilons", nargs="+", type=float,
                        default=[0.1, 1.0, 4.0])
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1011)))
    parser.add_argument("--rel", type=float, default=1e-7)
    parser.add_argument("--jsonl", type=Path, default=RESULT_JSONL)
    parser.add_argument("--summary-csv", type=Path, default=SUMMARY_CSV)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    args.jsonl.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if args.jsonl.exists():
        with open(args.jsonl) as f:
            records = [json.loads(line) for line in f if line.strip()]

    if not args.summarize_only:
        done = completed_keys(args.jsonl)
        with open(args.jsonl, "a") as out:
            for name in args.datasets:
                for eps in args.epsilons:
                    for seed in args.seeds:
                        if (name, eps, seed) in done:
                            print(f"skip {name} eps={eps} seed={seed}",
                                  flush=True)
                            continue
                        t0 = time.perf_counter()
                        print(f"run {name} eps={eps} seed={seed}", flush=True)
                        record = evaluate(name, eps, seed, solver_rel=args.rel)
                        record["solver_rel"] = args.rel
                        record["wall_time_s"] = time.perf_counter() - t0
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        out.flush()
                        records.append(record)
                        ft = record["methods"]["FTJMP"]
                        rad = record["methods"]["radial_uniform_mix"]
                        print(
                            f"  L1 radial={rad['mean_l1']:.5f} "
                            f"FT={ft['mean_l1']:.5f} "
                            f"ov={rad['overlap_max']:.2e} "
                            f"rho={rad.get('rho_after_affine', 0):.3f} "
                            f"time={record['wall_time_s']:.1f}s",
                            flush=True,
                        )

    df, paired_path = summarize(records, args.summary_csv)
    print(df.groupby(["dataset", "epsilon", "method"])[
        ["mean_l1", "mean_l2", "overlap_max", "objective_over_n2",
         "runtime_s"]
    ].median(numeric_only=True))
    print(f"\nwrote {args.summary_csv}")
    print(f"wrote {paired_path}")


if __name__ == "__main__":
    main()
