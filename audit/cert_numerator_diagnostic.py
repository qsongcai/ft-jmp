"""Lightweight finite-precision numerator audit for the T3+ certificate.

This script reruns only the six small certificate trajectories and their
controlled infeasible variants. It does not solve a QP reference and does not
rerun the large Loans workloads. For every archived checkpoint it records the
certificate numerator before the implementation's non-negative clip, the clip
magnitude, multiplier scale, negative-entry measure, and component terms.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from qp_reference import scenarios  # noqa: E402
from step3_cert_experiments import (  # noqa: E402
    T_QP,
    apg,
    build_scenario,
    perturb_q,
)

CHECKPOINTS = {1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1500, 3000}


def summarize_trace(rows):
    raw = np.array([r["numerator_raw"] for r in rows], dtype=float)
    clip = np.array([r["numerator_clip_magnitude"] for r in rows], dtype=float)
    eta_norm = np.array([r["eta_norm"] for r in rows], dtype=float)
    rho = np.array([r["rho"] for r in rows], dtype=float)
    clipped = [r for r in rows if r["numerator_clipped"]]
    return {
        "n_checkpoints": len(rows),
        "n_negative_raw": int(len(clipped)),
        "first_negative_iter": (clipped[0]["iter"] if clipped else None),
        "min_numerator_raw": float(raw.min()),
        "max_clip_magnitude": float(clip.max()),
        "max_eta_norm": float(eta_norm.max()),
        "max_rho": float(rho.max()),
        "negative_events": [
            {
                "iter": r["iter"],
                "numerator_raw": r["numerator_raw"],
                "clip_magnitude": r["numerator_clip_magnitude"],
                "rho": r["rho"],
                "C_reported": r["C"],
                "eta_norm": r["eta_norm"],
                "z_norm": r["z_norm"],
                "eta_z": r["eta_z"],
                "rho_eta_zcirc": r["rho_eta_zcirc"],
                "rho_half_distance_sq": r["rho_half_distance_sq"],
            }
            for r in clipped
        ],
    }


def run():
    rng = np.random.default_rng(77)
    output = {"T": T_QP, "checkpoints": sorted(CHECKPOINTS), "groups": {}}

    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)

        _, _, trace, _, _ = apg(
            solver, q, T_QP, model, test_fn=None,
            record_iters=CHECKPOINTS, max_iter=3000,
        )
        canonical_rows = [
            {"iter": it, **{k: v for k, v in info.items() if k != "zf"}}
            for it, info in trace
        ]

        q_inf = perturb_q(q, solver.workload, T_QP)
        inf_solver = FTJMP(model.cols, model.domain, solver.workload)
        _, _, inf_trace, _, _ = apg(
            inf_solver, q_inf, T_QP, model, test_fn=None,
            record_iters=CHECKPOINTS, max_iter=3000,
        )
        infeasible_rows = [
            {"iter": it, **{k: v for k, v in info.items() if k != "zf"}}
            for it, info in inf_trace
        ]

        output["groups"][name] = {
            "canonical": {
                "summary": summarize_trace(canonical_rows),
                "rows": canonical_rows,
            },
            "infeasible_variant": {
                "summary": summarize_trace(infeasible_rows),
                "rows": infeasible_rows,
            },
        }

    all_rows = []
    for group in output["groups"].values():
        all_rows.extend(group["canonical"]["rows"])
        all_rows.extend(group["infeasible_variant"]["rows"])
    output["overall"] = summarize_trace(all_rows)

    out_path = HERE / "results" / "cert_numerator_diagnostic.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(json.dumps(output["overall"], indent=2))
    for name, group in output["groups"].items():
        for variant, result in group.items():
            s = result["summary"]
            print(
                f"{name:18s} {variant:20s} "
                f"neg={s['n_negative_raw']:2d}/{s['n_checkpoints']:2d} "
                f"min_raw={s['min_numerator_raw']:.6e} "
                f"max_clip={s['max_clip_magnitude']:.6e} "
                f"max_eta={s['max_eta_norm']:.3e} "
                f"max_rho={s['max_rho']:.3e}"
            )
    print(f"saved {out_path}")


if __name__ == "__main__":
    run()
