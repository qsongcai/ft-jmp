"""A priori initial radius R0 and precision-driven budget (C-17).

R0 is derived from released quantities only and is shown to bound the true
initial dual radius R = ||eta*|| when eta_0 = 0. The script then derives the
iteration budget from the sublinear bound, records setup and verification
costs separately, and states the combined a priori/a posteriori stopping rule.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from qp_reference import scenarios  # noqa: E402
from step3_cert_experiments import build_scenario  # noqa: E402
from t3plus_loans import reconstruct  # noqa: E402

T_QP = 100.0
TARGETS = [1.0, 0.1, 0.01]


def norm_sq(g):
    return sum(float(np.sum(a ** 2)) for a in g.values())


def main():
    rng = np.random.default_rng(77)
    out = {}
    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)

        t0 = time.perf_counter()
        fresh = FTJMP(model.cols, model.domain, solver.workload)
        setup_s = time.perf_counter() - t0

        # affine projection P_A(q) = reconstruction at eta = 0
        zero = {C: np.zeros_like(t) for C, t in q.items()}
        z0 = reconstruct(fresh, q, zero, T_QP)
        zcirc = {C: np.full(q[C].shape, T_QP / q[C].size) for C in q}
        n_max = max(q[C].size for C in q)

        displacement_sq = norm_sq(
            {C: zcirc[C] - z0[C] for C in q})
        # Weak duality gives Nmax/(2T) * D^2.  Complementarity and the affine
        # projection identity sharpen the inner-product bound by factor two.
        r0_weak_duality = (
            n_max / (2.0 * T_QP) * displacement_sq
        )
        r0 = n_max / (4.0 * T_QP) * displacement_sq

        # measured optimum and its radius
        t0 = time.perf_counter()
        _, _, eta_star = fresh.solve(q, T_QP, rel=1e-12, return_eta=True)
        verify_s = time.perf_counter() - t0
        r_meas = float(np.linalg.norm(model.flatten(eta_star)))

        # precision-driven budgets: distance <= 2R/sqrt(K), gap <= 2R/K
        budgets = {
            f"dist<={e}": int(np.ceil(4.0 * r0 ** 2 / e ** 2))
            for e in TARGETS}

        out[name] = {
            "R0": r0,
            "R0_weak_duality": r0_weak_duality,
            "R0_improvement_factor": (
                r0_weak_duality / r0 if r0 > 0 else None
            ),
            "R_measured": r_meas,
            "R0_valid": r0 >= r_meas,
            "setup_s": setup_s,
            "verify_s": verify_s,
            "n_max": n_max,
            "zcirc_z0_distance_sq": displacement_sq,
            "budgets_R0": budgets,
        }

    with open(HERE / "results" / "r0_budget.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    for name, r in out.items():
        print(f"{name:16s} R0={r['R0']:.3e} R*={r['R_measured']:.3e} "
              f"valid={r['R0_valid']} setup={r['setup_s']:.4f}s "
              f"verify={r['verify_s']:.3f}s")
        print("    budgets:", r["budgets_R0"])
    print("saved results/r0_budget.json")


if __name__ == "__main__":
    main()
