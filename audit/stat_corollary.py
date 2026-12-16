"""Statistical corollary for the returned numerical candidate (C-18).

The exact-projection non-expansiveness is extended to a floating-point
candidate z with a certificate B on ||z-z*||. For a feasible comparison
table p:
  loose bound : ||z-p|| <= B + ||q-p||,
  tight bound : ||z-p|| <= B + sqrt(||q-p||^2 - [||q-z||-B]_+^2).
The tight form replaces the unknown projection movement by the observed
movement minus B. The script checks actual <= tight <= loose on every
scenario, using the uniform feasible point as p.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from qp_reference import scenarios  # noqa: E402
from step3_cert_experiments import build_scenario  # noqa: E402
from t3plus_loans import reconstruct, flatten_norm_sq  # noqa: E402

T_QP = 100.0


def main():
    rng = np.random.default_rng(77)
    out = {}
    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)
        z, _, eta = solver.solve(q, T_QP, rel=1e-7, return_eta=True)

        eta_hat = {C: np.maximum(eta[C], 0.0) for C in eta}
        z_hat = reconstruct(solver, q, eta_hat, T_QP)
        delta = np.sqrt(flatten_norm_sq(
            {C: z[C] - z_hat[C] for C in z}))
        from t3plus_loans import t3plus_certificate
        c, _, _ = t3plus_certificate(solver, z_hat, eta_hat, T_QP)
        bound = delta + c

        # feasible comparison table p = uniform point
        p = {C: np.full(q[C].shape, T_QP / q[C].size) for C in q}

        qp = np.sqrt(flatten_norm_sq({C: q[C] - p[C] for C in q}))
        qz = np.sqrt(flatten_norm_sq({C: q[C] - z[C] for C in q}))
        actual = np.sqrt(flatten_norm_sq({C: z[C] - p[C] for C in z}))

        loose = bound + qp
        move = max(qz - bound, 0.0)
        tight = bound + np.sqrt(max(qp ** 2 - move ** 2, 0.0))

        out[name] = {
            "B": bound, "actual": actual, "loose": loose, "tight": tight,
            "holds": bool(actual <= tight + 1e-9),
            "tight_no_worse": bool(tight <= loose + 1e-12),
        }

    with open(HERE / "results" / "stat_corollary.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    for name, r in out.items():
        print(f"{name:16s} actual={r['actual']:.3e} tight={r['tight']:.3e} "
              f"loose={r['loose']:.3e} holds={r['holds']} "
              f"tight<=loose={r['tight_no_worse']}")
    print("saved results/stat_corollary.json")


if __name__ == "__main__":
    main()
