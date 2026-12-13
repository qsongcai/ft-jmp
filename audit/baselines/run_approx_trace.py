"""Continuous overlap trajectory for the Approx-PGM baseline (K=64).

Unlike run_approx_pgm.py, which restarts from the initial point at every
iteration count, this runs one continuous mirror-descent trajectory per
epsilon and samples the overlap-consistency residual at a fixed round interval
inside the optimizer callback. The sampled residual uses the same acceptance
criterion as the FT-JMP certificate. Output: one CSV row per sampled round.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)

from mbi import Domain, LinearMeasurement, DatavectorQuery  # noqa: E402
from mbi.approximate_oracles import ApproxMirrorDescent  # noqa: E402
from mbi.marginal_loss import from_linear_measurements  # noqa: E402

THRESHOLD = 1e-7


def _cols_order(clique, cols):
    return tuple(sorted(clique, key=lambda a: cols.index(a)))


def build_measurements(meta, arrays):
    measurements = []
    cols = meta["cols"]
    for i, tab in enumerate(meta["tables"]):
        y = arrays[f"ivw_{i}"].astype(float)
        clique = _cols_order(tab["clique"], cols)
        measurements.append(
            LinearMeasurement(noisy_measurement=y, clique=clique,
                             stddev=1.0, query=DatavectorQuery()))
    return measurements


def project_tables(estimator_out, meta, domain):
    tables = {}
    cols = meta["cols"]
    for i, tab in enumerate(meta["tables"]):
        clique = tuple(tab["clique"])
        co = _cols_order(tab["clique"], cols)
        factor = estimator_out.project(co)
        vec = np.asarray(factor.datavector(), dtype=float)
        tables[clique] = vec.reshape(tab["shape"])
    return tables


def _sum_to(tab, cols, C, J):
    axes = tuple(i for i, a in enumerate(sorted(C, key=lambda x: cols.index(x)))
                 if a not in J)
    return tab.sum(axis=axes) if axes else tab


def overlap_max(tables, cols, n):
    out = []
    keys = list(tables.keys())
    for i in range(len(keys)):
        for k in range(i + 1, len(keys)):
            C, Cp = keys[i], keys[k]
            J = frozenset(C) & frozenset(Cp)
            if not J or len(J) > 2:
                continue
            m1 = _sum_to(tables[C], cols, C, J)
            m2 = _sum_to(tables[Cp], cols, Cp, J)
            out.append(float(np.abs(m1 - m2).sum()) / n)
    return float(np.max(out)) if out else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript-dir", required=True)
    ap.add_argument("--stem", required=True)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--sample", type=int, default=10)
    ap.add_argument("--oracle-iters", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.load(open(Path(args.transcript_dir) / f"{args.stem}.json"))
    arrays = np.load(Path(args.transcript_dir) / f"{args.stem}.npz")
    domain = Domain.fromdict(meta["domain"])
    measurements = build_measurements(meta, arrays)
    loss = from_linear_measurements(measurements, domain)
    L = float(loss.lipschitz)
    T = meta["T"]
    stepsize = 2.0 / (L * T)
    n, cols = meta["n"], meta["cols"]

    estimator = ApproxMirrorDescent(stepsize=stepsize,
                                     oracle_iters=args.oracle_iters)
    rows = []
    counter = {"k": 0}

    def callback(mu):
        counter["k"] += 1
        if counter["k"] % args.sample == 0 or counter["k"] == args.iters:
            tables = project_tables(mu, meta, domain)
            rows.append({"epsilon": meta["epsilon"], "seed": meta["seed"],
                         "round": counter["k"],
                         "max_overlap": overlap_max(tables, cols, n)})

    t0 = time.time()
    estimator.estimate(domain, loss, known_total=T,
                       iters=args.iters, callback_fn=callback)
    wall = time.time() - t0
    for r in rows:
        r["wall_s"] = f"{wall:.3f}"
    print(f"sampled {len(rows)} rounds in {wall:.1f}s; "
          f"final overlap={rows[-1]['max_overlap']:.4e}")

    write_header = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
