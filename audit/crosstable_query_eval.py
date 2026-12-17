"""Cross-table query truth-error evaluation on Adult-56.

Motivation
----------
Per-table L1 against the full three-way truth is already reported.  This
script evaluates query paths that span the overlap structure:

1. Rollup marginals (one-way and two-way) obtained from each released
   three-way table, compared with the same marginals derived from the clean
   data.  These are linear aggregations of table error, so they are not
   independent information; they correspond to OLAP rollup/drill queries.
2. Path disagreement: the same lower-dimensional query reached by
   marginalizing different containing tables.  FT-JMP enforces these
   equalities by construction, so this metric is a sanity check and is near
   zero for IVW as well; it is NOT the evidence of improved truth error.
3. Conditional-distribution TV for income given each table's other two
   attributes, a nonlinear report-style query.  Cells whose true parent
   count is below MIN_PARENT are excluded, and invalid method denominators
   (negative or zero totals) are reported separately as an invalid fraction.

Methods: raw IVW, independent per-table simplex projection, and FT-JMP.
Paired seeds and bootstrap intervals match audit/paired_utility.py.

All truth marginals come from the clean Adult records, so this measures
reconstruction error against the full-data counts, the same protocol as the
existing L1 experiments; it is not a held-out train/test classifier study.
"""
import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP  # noqa: E402
from ftjmp import postprocess as pp  # noqa: E402
from cert_matrixfree import _marginalize  # noqa: E402
from historical_confirm import build_dataset, generic_transcript  # noqa: E402

MIN_PARENT = 20.0
DEN_EPS = 1e-8
SEEDS = list(range(1001, 1011))


def rollup_queries(tables, solver, orders=(1, 2)):
    """Return {order: {J: [marginal arrays from containing tables]}}."""
    out = {r: {} for r in orders}
    for C, arr in tables.items():
        ord_c = solver._ord_C(C)
        for r in orders:
            for tup in combinations(ord_c, r):
                J = frozenset(tup)
                m = _marginalize(arr, ord_c, J)
                out[r].setdefault(J, []).append(m)
    return out


def truth_rollups(true, solver, orders=(1, 2)):
    out = {r: {} for r in orders}
    for C, arr in true.items():
        ord_c = solver._ord_C(C)
        for r in orders:
            for tup in combinations(ord_c, r):
                J = frozenset(tup)
                if J not in out[r]:
                    out[r][J] = _marginalize(arr, ord_c, J)
    return out


def l1(a, b, n):
    return float(np.abs(a - b).sum() / n)


def evaluate_rollups(tables, truth_q, paths, n):
    res = {}
    for r in (1, 2):
        err, dis = [], []
        for J, estimates in paths[r].items():
            t = truth_q[r][J]
            err.append(np.mean([l1(m, t, n) for m in estimates]))
            if len(estimates) > 1:
                stack = np.stack(estimates, axis=0)
                spread = (stack.max(axis=0) - stack.min(axis=0)).sum() / n
                dis.append(float(spread))
        res[f"l1_{r}way"] = float(np.mean(err))
        res[f"dis_{r}way"] = float(np.mean(dis)) if dis else 0.0
    return res


def conditional_tv_joint(method_tables, true, solver, y_name, n):
    """Conditional TV on the SAME parent cells for every method.

    For each three-way table containing the target attribute, parent cells
    must have true count >= MIN_PARENT and a positive conditioning total in
    every compared method.  TV is averaged over this common support with
    true-parent weights so methods are paired on identical queries.

    Also returns, per method, the true-parent-weighted fraction of eligible
    cells that method cannot answer (non-positive denominator), and the
    overall common-support coverage of eligible parent mass.
    """
    tvs = {m: [] for m in method_tables}
    invalid = {m: [] for m in method_tables}
    weights = []
    cover_num = cover_den = 0.0

    for C, t in true.items():
        if y_name not in C:
            continue
        ord_c = solver._ord_C(C)
        yaxis = ord_c.index(y_name)

        denom_t = t.sum(axis=yaxis)
        parent_w = denom_t / n
        eligible = denom_t >= MIN_PARENT
        if not eligible.any():
            continue

        valid_masks = {}
        denoms = {}
        for m, tables in method_tables.items():
            denom_z = tables[C].sum(axis=yaxis)
            denoms[m] = denom_z
            valid_masks[m] = denom_z > DEN_EPS
            bad = eligible & ~valid_masks[m]
            invalid[m].append(
                float(parent_w[bad].sum() / parent_w[eligible].sum()))

        common = eligible.copy()
        for mask in valid_masks.values():
            common &= mask
        if not common.any():
            continue

        p_t = np.zeros_like(t)
        np.divide(t, np.expand_dims(denom_t, axis=yaxis),
                  out=p_t, where=np.expand_dims(eligible, axis=yaxis))

        w = parent_w[common]
        weights.append(float(w.sum()))
        cover_num += float(parent_w[common].sum())
        cover_den += float(parent_w[eligible].sum())

        for m, tables in method_tables.items():
            z = tables[C]
            denom_z = denoms[m]
            p_z = np.zeros_like(z)
            np.divide(z, np.expand_dims(denom_z, axis=yaxis),
                      out=p_z, where=np.expand_dims(common, axis=yaxis))
            tv_cell = 0.5 * np.abs(p_z - p_t).sum(axis=yaxis)
            tvs[m].append(float((tv_cell[common] * w).sum() / w.sum()))

    wsum = sum(weights)
    result = {}
    for m in method_tables:
        result[f"cond_tv_{m}"] = (
            float(sum(v * w for v, w in zip(tvs[m], weights)) / wsum)
            if tvs[m] else float("nan"))
        result[f"invalid_{m}"] = (
            float(np.mean(invalid[m])) if invalid[m] else 0.0)
    result["cond_common_coverage"] = (
        cover_num / cover_den if cover_den > 0 else 0.0)
    return result


def run_seed(epsilon, seed):
    X, domain, cols, workload = build_dataset("adult")
    n = X.shape[0]
    q, T, true = generic_transcript(X, domain, cols, workload, epsilon, seed)

    solver = FTJMP(cols, domain, workload)
    ft, iters = solver.solve(q, T)
    simp = pp.apply_per_table(q, lambda a: pp.simplex_project(a, T))

    truth_q = truth_rollups(true, solver)
    method_tables = {"ivw": q, "simplex": simp, "ftjmp": ft}
    cond = conditional_tv_joint(method_tables, true, solver,
                                "income>50K", n)
    rows = []
    for method, tables in method_tables.items():
        paths = rollup_queries(tables, solver)
        row = {"epsilon": epsilon, "seed": seed, "method": method,
               "iters": iters if method == "ftjmp" else ""}
        row.update(evaluate_rollups(tables, truth_q, paths, n))
        row["cond_tv"] = cond[f"cond_tv_{method}"]
        row["cond_invalid_frac"] = cond[f"invalid_{method}"]
        row["cond_common_coverage"] = cond["cond_common_coverage"]
        rows.append(row)
    return rows


def paired_summary(rows, metric, baseline):
    by = {}
    for r in rows:
        if r["method"] in ("ftjmp", baseline):
            by.setdefault((r["epsilon"], r["seed"]), {})[r["method"]] = r[metric]
    out = []
    for eps in sorted({k[0] for k in by}):
        pairs = [(v["ftjmp"], v[baseline])
                 for (e, _s), v in by.items()
                 if e == eps and len(v) == 2]
        ft = np.array([p[0] for p in pairs])
        bs = np.array([p[1] for p in pairs])
        delta = ft - bs
        rng = np.random.default_rng(0)
        boots = np.array([
            delta[rng.integers(0, len(delta), len(delta))].mean()
            for _ in range(5000)
        ])
        out.append({
            "epsilon": eps,
            "metric": metric,
            "baseline": baseline,
            "n": len(pairs),
            "ft_mean": float(ft.mean()),
            "baseline_mean": float(bs.mean()),
            "mean_delta_ft_minus_baseline": float(delta.mean()),
            "boot95_ci": [float(np.percentile(boots, 2.5)),
                          float(np.percentile(boots, 97.5))],
            "ft_wins": int(np.sum(delta < 0)),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", default="0.1,1.0")
    ap.add_argument("--seeds", default="")
    args = ap.parse_args()

    eps_list = [float(x) for x in args.eps.split(",")]
    seeds = ([int(x) for x in args.seeds.split(",")]
             if args.seeds else SEEDS)

    resdir = HERE / "results"
    resdir.mkdir(exist_ok=True)
    csv_path = resdir / "crosstable_queries.csv"

    fieldnames = ["epsilon", "seed", "method", "iters",
                  "l1_1way", "l1_2way", "dis_1way", "dis_2way",
                  "cond_tv", "cond_invalid_frac", "cond_common_coverage"]
    all_rows = []
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for eps in eps_list:
            for seed in seeds:
                rows = run_seed(eps, seed)
                w.writerows(rows)
                f.flush()
                all_rows.extend(rows)
                ft = next(r for r in rows if r["method"] == "ftjmp")
                print(f"eps={eps} seed={seed} "
                      f"l1_2way ft={ft['l1_2way']:.5f} "
                      f"dis2={ft['dis_2way']:.2e} "
                      f"tv={ft['cond_tv']:.4f}", flush=True)

    summary = []
    for baseline in ("simplex", "ivw"):
        for metric in ("l1_2way", "l1_1way", "cond_tv"):
            summary.extend(paired_summary(all_rows, metric, baseline))
    with open(resdir / "crosstable_queries_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
