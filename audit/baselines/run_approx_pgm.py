"""Approx-PGM baseline acceptance on the identical FT-JMP transcript input.

Runs mbi 2.0.0 ``ApproxMirrorDescent`` (convex GBP oracle, one inner iteration)
on the IVW marginal tables exported by ``export_transcripts.py``, then applies
the same overlap-consistency check used by the FT-JMP certificate: for every
pair of tables sharing a one- or two-way sub-marginal, the normalized L1
difference of the projected sub-marginals is divided by the record count, and
the maximum is reported.

The script is deterministic given the transcript; the only swept knob is the
outer iteration count (``--iters``), matching the convergence-trajectory
comparison in the manuscript.
"""
import argparse
import csv
import json
import os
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


def load_transcript(stem_dir: str, stem: str):
    meta = json.load(open(Path(stem_dir) / f"{stem}.json"))
    arrays = np.load(Path(stem_dir) / f"{stem}.npz")
    return meta, arrays


def _cols_order(clique, cols):
    return tuple(sorted(clique, key=lambda a: cols.index(a)))


def build_measurements(meta, arrays):
    measurements = []
    cols = meta["cols"]
    for i, tab in enumerate(meta["tables"]):
        y = arrays[f"ivw_{i}"].astype(float)
        # mbi organizes each Factor by the clique attribute order; the
        # transcript arrays are in cols (domain) order, so pass the clique in
        # cols order to keep the flat vector axis-aligned.
        clique = _cols_order(tab["clique"], cols)
        measurements.append(
            LinearMeasurement(
                noisy_measurement=y,
                clique=clique,
                stddev=1.0,
                query=DatavectorQuery(),
            )
        )
    return measurements


def project_tables(estimator_out, meta, domain):
    """Return {clique_tuple: ndarray} in the stored cols-order shape."""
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
    if not axes:
        return tab
    return tab.sum(axis=axes)


def overlap_discrepancies(tables, cols, n):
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
    return np.array(out)


def evaluate(tables, meta):
    n = meta["n"]
    cols = meta["cols"]
    ov = overlap_discrepancies(tables, cols, n)
    totals = np.array([a.sum() for a in tables.values()])
    T = meta["T"]
    cells = np.concatenate([a.reshape(-1) for a in tables.values()])
    return {
        "max_overlap": float(ov.max()) if len(ov) else 0.0,
        "max_total_deviation": float(np.max(np.abs(totals - T))),
        "min_cell": float(cells.min()),
        "mean_total": float(totals.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcript-dir", required=True)
    ap.add_argument("--stem", required=True,
                    help="transcript filename stem, e.g. loans_K1024_eps1.0_seed1001")
    ap.add_argument("--iters", type=int, nargs="+", required=True)
    ap.add_argument("--stepsize", default=None,
                    help="fixed step size; 'theory' or blank uses 2/(L*T)")
    ap.add_argument("--oracle-iters", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta, arrays = load_transcript(args.transcript_dir, args.stem)
    domain = Domain.fromdict(meta["domain"])
    measurements = build_measurements(meta, arrays)
    loss = from_linear_measurements(measurements, domain)
    L = float(loss.lipschitz)
    T = meta["T"]
    if args.stepsize is None or args.stepsize == "theory":
        stepsize = 2.0 / (L * T)
    else:
        stepsize = float(args.stepsize)

    estimator = ApproxMirrorDescent(
        stepsize=stepsize, oracle_iters=args.oracle_iters)

    rows = []
    for iters in args.iters:
        t0 = time.time()
        out = estimator.estimate(
            domain, loss, known_total=T, iters=iters)
        tables = project_tables(out, meta, domain)
        metrics = evaluate(tables, meta)
        wall = time.time() - t0
        passed = metrics["max_overlap"] <= THRESHOLD
        rows.append({
            "dataset": meta["dataset"],
            "K": meta["K"],
            "epsilon": meta["epsilon"],
            "seed": meta["seed"],
            "iters": iters,
            "n_tables": meta["n_tables"],
            "lipschitz": f"{L:.6e}",
            "stepsize": f"{stepsize:.6e}",
            "max_overlap": f"{metrics['max_overlap']:.6e}",
            "max_total_deviation": f"{metrics['max_total_deviation']:.6e}",
            "min_cell": f"{metrics['min_cell']:.6e}",
            "mean_total": f"{metrics['mean_total']:.6e}",
            "passed": passed,
            "wall_s": f"{wall:.3f}",
        })
        print(rows[-1])

    write_header = not Path(args.out).exists()
    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
