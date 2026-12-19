"""Per-clique decomposition of the Salary epsilon=1 FT-JMP/simplex reversal.

The script regenerates the same deterministic AIM+GReM transcripts used by
``newds_transcript.run_newds`` and evaluates IVW-affine, per-table simplex,
uniform-mixing radial repair, and FT-JMP separately for every released clique.
It is a descriptive error decomposition; it does not identify a causal repair
mechanism.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
CHAT_ROOT = HERE.parents[1]
DEFAULT_UPSTREAM = CHAT_ROOT / "tens_daderp"
if DEFAULT_UPSTREAM.exists():
    os.environ.setdefault("AIM_DADERP_PATH", str(DEFAULT_UPSTREAM))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp.postprocess import _sum_to, simplex_project  # noqa: E402
from newds_transcript import run_newds  # noqa: E402
from radial_repair_qp import affine_project, negative_rho  # noqa: E402

RESULTS = HERE / "results"
EPSILON = 1.0


def attrs_label(clique, cols):
    return "|".join(sorted(clique, key=cols.index))


def marginal_subsets(clique):
    attrs = list(clique)
    subsets = []
    for mask in range(1, 2 ** len(attrs) - 1):
        subset = frozenset(a for i, a in enumerate(attrs) if mask & (1 << i))
        if subset:
            subsets.append(subset)
    return subsets


def low_order_error(table, true_table, clique, cols, n):
    """Mean normalized L1 over all nonempty proper marginals of a clique."""
    subsets = marginal_subsets(clique)
    errors = []
    for subset in subsets:
        pred_m = _sum_to(table, cols, clique, subset)
        true_m = _sum_to(true_table, cols, clique, subset)
        errors.append(float(np.abs(pred_m - true_m).sum() / n))
    return float(np.mean(errors)), errors


def incident_overlap_max(tables, clique, workload, cols, n):
    values = [0.0]
    for other in workload:
        if other == clique:
            continue
        intersection = clique & other
        if not intersection or len(intersection) > 2:
            continue
        left = _sum_to(tables[clique], cols, clique, intersection)
        right = _sum_to(tables[other], cols, other, intersection)
        values.append(float(np.abs(left - right).sum() / n))
    return max(values)


def per_clique_metrics(tables, true, q, z0, rho_c, workload, cols, n, T):
    rows = []
    for idx, clique in enumerate(workload):
        pred = np.asarray(tables[clique], dtype=float)
        target = np.asarray(true[clique], dtype=float)
        noisy = np.asarray(q[clique], dtype=float)
        affine = np.asarray(z0[clique], dtype=float)
        low_mean, _ = low_order_error(pred, target, clique, cols, n)
        rows.append({
            "clique_id": idx,
            "attributes": attrs_label(clique, cols),
            "cells": int(pred.size),
            "l1": float(np.abs(pred - target).sum() / n),
            "l2": float(np.sqrt(np.sum((pred - target) ** 2)) / n),
            "low_order_marginal_l1": low_mean,
            "overlap_incident_max": incident_overlap_max(
                tables, clique, workload, cols, n
            ),
            "movement_from_q_sq_over_n2": float(
                np.sum((pred - noisy) ** 2) / (n * n)
            ),
            "negative_cell_fraction_q": float(np.mean(noisy < 0.0)),
            "negative_mass_q_over_T": float(
                np.maximum(-noisy, 0.0).sum() / T
            ),
            "rho_c": float(rho_c[idx]),
            "min_cell": float(pred.min()),
        })
    return rows


def run_seed(seed, rel):
    transcript = run_newds("salary", EPSILON, seed)
    cols = transcript["cols"]
    domain = transcript["domain"]
    workload = transcript["workload"]
    q = transcript["ivw"]
    true = transcript["true"]
    n = transcript["n"]
    T = transcript["T"]

    solver = FTJMP(cols, domain, workload)

    t0 = time.perf_counter()
    z0 = affine_project(solver, q, T)
    affine_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    simplex = {C: simplex_project(q[C], T) for C in workload}
    simplex_s = time.perf_counter() - t0

    rho_global = negative_rho(z0, workload, T)
    uniform = {
        C: np.full_like(z0[C], T / z0[C].size, dtype=float)
        for C in workload
    }
    t0 = time.perf_counter()
    radial = {
        C: (z0[C] + rho_global * uniform[C]) / (1.0 + rho_global)
        for C in workload
    }
    radial_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ft_tables, iterations = solver.solve(q, T, rel=rel)
    ft_s = time.perf_counter() - t0

    rho_by_clique = [
        z0[C].size / T * float(np.maximum(-z0[C], 0.0).max())
        for C in workload
    ]

    methods = {
        "ivw_affine": (z0, affine_s, None),
        "simplex": (simplex, simplex_s, None),
        "radial_uniform_mix": (radial, radial_s, None),
        "ftjmp": (ft_tables, ft_s, int(iterations)),
    }

    long_rows = []
    seed_totals = {"seed": seed, "n": n, "T": T, "K": len(workload),
                   "rho_global": rho_global, "iterations": int(iterations)}
    for method, (tables, runtime, iters) in methods.items():
        clique_rows = per_clique_metrics(
            tables, true, q, z0, rho_by_clique,
            workload, cols, n, T,
        )
        mean_l1 = float(np.mean([r["l1"] for r in clique_rows]))
        mean_l2 = float(np.mean([r["l2"] for r in clique_rows]))
        seed_totals[f"{method}_mean_l1"] = mean_l1
        seed_totals[f"{method}_mean_l2"] = mean_l2
        seed_totals[f"{method}_runtime_s"] = runtime
        if iters is not None:
            seed_totals[f"{method}_iterations"] = iters
        for row in clique_rows:
            row.update({"seed": seed, "epsilon": EPSILON, "method": method})
            long_rows.append(row)

    # Leave-one-clique-out FT-simplex differences, averaged over the other
    # cliques within each seed.
    df_seed = pd.DataFrame([
        r for r in long_rows if r["method"] in {"simplex", "ftjmp"}
    ])
    pivot = df_seed.pivot_table(
        index="clique_id", columns="method", values="l1"
    )
    delta = pivot["ftjmp"] - pivot["simplex"]
    seed_totals["ft_minus_simplex_mean_l1"] = float(delta.mean())
    for clique_id, value in delta.items():
        seed_totals[f"loo_exclude_{clique_id}_delta"] = float(
            delta.drop(index=clique_id).mean()
        )

    return long_rows, seed_totals


def summarize(long_df, seed_df):
    keys = ["clique_id", "attributes", "cells"]
    methods = ["simplex", "radial_uniform_mix", "ftjmp"]

    wide = long_df.pivot_table(
        index=["seed", "clique_id", "attributes", "cells"],
        columns="method",
        values=[
            "l1", "l2", "low_order_marginal_l1", "overlap_incident_max",
            "movement_from_q_sq_over_n2", "negative_cell_fraction_q",
            "negative_mass_q_over_T", "rho_c", "min_cell",
        ],
    )
    wide.columns = [f"{metric}_{method}" for metric, method in wide.columns]
    wide = wide.reset_index()
    wide["delta_ft_minus_simplex_l1"] = (
        wide["l1_ftjmp"] - wide["l1_simplex"]
    )
    wide["delta_ft_minus_radial_l1"] = (
        wide["l1_ftjmp"] - wide["l1_radial_uniform_mix"]
    )
    wide["delta_low_order_ft_minus_simplex"] = (
        wide["low_order_marginal_l1_ftjmp"]
        - wide["low_order_marginal_l1_simplex"]
    )

    agg_dict = {
        "cells": "first",
        "l1_simplex": "mean",
        "l1_radial_uniform_mix": "mean",
        "l1_ftjmp": "mean",
        "delta_ft_minus_simplex_l1": ["mean", "median", "std"],
        "delta_ft_minus_radial_l1": "mean",
        "low_order_marginal_l1_simplex": "mean",
        "low_order_marginal_l1_ftjmp": "mean",
        "delta_low_order_ft_minus_simplex": "mean",
        "overlap_incident_max_simplex": "max",
        "overlap_incident_max_radial_uniform_mix": "max",
        "overlap_incident_max_ftjmp": "max",
        "negative_cell_fraction_q_simplex": "mean",
        "negative_mass_q_over_T_simplex": "mean",
        "rho_c_simplex": "max",
        "movement_from_q_sq_over_n2_simplex": "mean",
        "movement_from_q_sq_over_n2_ftjmp": "mean",
    }
    clique_summary = wide.groupby(
        ["clique_id", "attributes"], as_index=False
    ).agg(agg_dict)
    clique_summary.columns = [
        "_".join([str(x) for x in col if x]) if isinstance(col, tuple) else col
        for col in clique_summary.columns
    ]
    ft_wins = (
        wide.assign(ft_worse=wide["delta_ft_minus_simplex_l1"] > 0)
        .groupby(["clique_id", "attributes"], as_index=False)["ft_worse"]
        .sum()
        .rename(columns={"ft_worse": "ft_worse_seeds"})
    )
    clique_summary = clique_summary.merge(
        ft_wins, on=["clique_id", "attributes"]
    )
    k = int(long_df["clique_id"].nunique())
    clique_summary["mean_contribution_to_paired_delta"] = (
        clique_summary["delta_ft_minus_simplex_l1_mean"] / k
    )
    clique_summary = clique_summary.sort_values(
        "delta_ft_minus_simplex_l1_mean", ascending=False
    ).reset_index(drop=True)

    loo_cols = [c for c in seed_df.columns if c.startswith("loo_exclude_")]
    loo_means = seed_df[loo_cols].mean().sort_values(ascending=False)
    loo_summary = pd.DataFrame({
        "excluded_clique_id": [
            int(c.replace("loo_exclude_", "").replace("_delta", ""))
            for c in loo_means.index
        ],
        "mean_loo_delta": loo_means.values,
    })
    attr_map = (
        clique_summary.set_index("clique_id")["attributes"].to_dict()
    )
    loo_summary["attributes"] = loo_summary["excluded_clique_id"].map(attr_map)

    pooled = wide[[
        "delta_ft_minus_simplex_l1",
        "negative_mass_q_over_T_simplex",
        "negative_cell_fraction_q_simplex",
        "rho_c_simplex",
        "low_order_marginal_l1_simplex",
    ]].copy()
    pooled.columns = [
        "delta", "neg_mass_over_T", "neg_fraction", "rho_c",
        "low_order_simplex_error",
    ]
    corr_pooled = pooled.corr(method="spearman")["delta"].drop("delta")

    clique_corr = clique_summary[[
        "delta_ft_minus_simplex_l1_mean",
        "negative_mass_q_over_T_simplex_mean",
        "negative_cell_fraction_q_simplex_mean",
        "rho_c_simplex_max",
        "low_order_marginal_l1_simplex_mean",
    ]].corr(method="spearman")["delta_ft_minus_simplex_l1_mean"].drop(
        "delta_ft_minus_simplex_l1_mean"
    )

    positive = wide.loc[wide["delta_ft_minus_simplex_l1"] > 0,
                        "delta_ft_minus_simplex_l1"]
    negative = -wide.loc[wide["delta_ft_minus_simplex_l1"] < 0,
                         "delta_ft_minus_simplex_l1"]
    total_positive = float(positive.sum())
    concentration = []
    for _, row in clique_summary.iterrows():
        cid = row["clique_id"]
        mass = float(
            wide.loc[(wide["clique_id"] == cid) &
                     (wide["delta_ft_minus_simplex_l1"] > 0),
                     "delta_ft_minus_simplex_l1"].sum()
        )
        concentration.append({
            "clique_id": int(cid),
            "attributes": row["attributes"],
            "positive_delta_mass": mass,
            "share_of_positive_delta": (
                mass / total_positive if total_positive > 0 else None
            ),
        })
    concentration_df = pd.DataFrame(concentration).sort_values(
        "positive_delta_mass", ascending=False
    )

    summary = {
        "dataset": "salary",
        "epsilon": EPSILON,
        "seeds": sorted(seed_df["seed"].astype(int).tolist()),
        "n_seeds": int(len(seed_df)),
        "K": k,
        "mean_seed_delta": float(seed_df["ft_minus_simplex_mean_l1"].mean()),
        "seed_deltas": seed_df["ft_minus_simplex_mean_l1"].tolist(),
        "ft_worse_seeds": int(
            (seed_df["ft_minus_simplex_mean_l1"] > 0).sum()
        ),
        "mean_simplex_l1": float(seed_df["simplex_mean_l1"].mean()),
        "mean_radial_l1": float(seed_df["radial_uniform_mix_mean_l1"].mean()),
        "mean_ft_l1": float(seed_df["ftjmp_mean_l1"].mean()),
        "mean_loo_delta_min": float(loo_summary["mean_loo_delta"].min()),
        "mean_loo_delta_max": float(loo_summary["mean_loo_delta"].max()),
        "all_loo_deltas_positive": bool(
            (loo_summary["mean_loo_delta"] > 0).all()
        ),
        "spearman_pooled": {k: float(v) for k, v in corr_pooled.items()},
        "spearman_clique_mean": {k: float(v) for k, v in clique_corr.items()},
        "top_positive_share": concentration_df.head(5)[
            "share_of_positive_delta"
        ].fillna(0).tolist(),
        "top_positive_attributes": concentration_df.head(5)[
            "attributes"
        ].tolist(),
    }
    return clique_summary, loo_summary, concentration_df, summary


def write_tex_table(clique_summary, path):
    cols = [
        "attributes", "l1_simplex_mean", "l1_ftjmp_mean",
        "delta_ft_minus_simplex_l1_mean", "ft_worse_seeds",
        "negative_mass_q_over_T_simplex_mean", "rho_c_simplex_max",
    ]
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Attributes & Simplex $L_1$ & FT-JMP $L_1$ & $\Delta L_1$ & "
        r"FT worse & Neg. mass/$T$ & $\rho_C$ \\",
        r"\midrule",
    ]
    for _, r in clique_summary.iterrows():
        lines.append(
            f"{r['attributes'].replace('|', ', ').replace('organization-name', 'org.')} & "
            f"{r['l1_simplex_mean']:.4f} & "
            f"{r['l1_ftjmp_mean']:.4f} & "
            f"{r['delta_ft_minus_simplex_l1_mean']:+.4f} & "
            f"{int(r['ft_worse_seeds'])}/10 & "
            f"{r['negative_mass_q_over_T_simplex_mean']:.3f} & "
            f"{r['rho_c_simplex_max']:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=list(range(1001, 1011)))
    parser.add_argument("--rel", type=float, default=1e-9)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    RESULTS.mkdir(parents=True, exist_ok=True)

    all_long, all_seed = [], []
    for seed in args.seeds:
        t0 = time.perf_counter()
        print(f"Salary eps=1 seed={seed} rel={args.rel}", flush=True)
        long_rows, seed_totals = run_seed(seed, args.rel)
        seed_totals["wall_time_s"] = time.perf_counter() - t0
        print(
            f"  delta={seed_totals['ft_minus_simplex_mean_l1']:+.6f} "
            f"FT={seed_totals['ftjmp_mean_l1']:.6f} "
            f"simplex={seed_totals['simplex_mean_l1']:.6f} "
            f"time={seed_totals['wall_time_s']:.1f}s",
            flush=True,
        )
        all_long.extend(long_rows)
        all_seed.append(seed_totals)

    long_df = pd.DataFrame(all_long)
    seed_df = pd.DataFrame(all_seed)
    clique_df, loo_df, concentration_df, summary = summarize(long_df, seed_df)

    long_path = RESULTS / "salary_reversal_by_table.csv"
    seed_path = RESULTS / "salary_reversal_seed_summary.csv"
    clique_path = RESULTS / "salary_reversal_clique_summary.csv"
    loo_path = RESULTS / "salary_reversal_leave_one_out.csv"
    concentration_path = RESULTS / "salary_reversal_delta_concentration.csv"
    json_path = RESULTS / "salary_reversal_summary.json"
    tex_path = RESULTS / "salary_reversal_clique_rows.tex"

    long_df.to_csv(long_path, index=False)
    seed_df.to_csv(seed_path, index=False)
    clique_df.to_csv(clique_path, index=False)
    loo_df.to_csv(loo_path, index=False)
    concentration_df.to_csv(concentration_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_tex_table(clique_df, tex_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved {long_path}")
    print(f"saved {clique_path}")


if __name__ == "__main__":
    main()
