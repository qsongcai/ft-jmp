"""Restart ablation on the small scenarios (C-16).

Three matrix-free dual methods are compared on the same input:
  PG            plain proximal fixed point, no momentum,
  FISTA         accelerated, no restart,
  FISTA-restart the production adaptive-restart rule.

PG and zero-initialized Dykstra are the same dual fixed point, so one curve
is drawn and the equivalence is stated. At every iteration the script records
the dual objective gap against a high-accuracy reference, the primal distance
to the reference, and the restart points. Segment lengths and the potential
S_m are reported for the restarted method, with the theoretical sublinear
bound overlaid using the measured initial radius. The dense ExplicitModel is
used only for the small reference, not for the methods under test.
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
from step3_cert_experiments import build_scenario, reference_qp  # noqa: E402

T_QP = 100.0
MAX_ITER = 3000


def dual_value(solver, q, eta, T):
    """Matrix-free d(eta) = 0.5||z_eta-q||^2 - eta^T z_eta."""
    ad, aq = solver.adjoint(eta), solver.adjoint(q)
    x = {frozenset(): np.array([T])}
    for S in solver.blocks:
        if S != frozenset():
            x[S] = (ad[S] + aq[S]) / solver.w[S]
    z = solver.forward(x)
    fit = 0.5 * sum(float(np.sum((z[C] - q[C]) ** 2)) for C in z)
    eta_z = sum(float(np.sum(eta[C] * z[C])) for C in z)
    return fit - eta_z, z


def trace_method(solver, q, T, mode, max_iter=MAX_ITER):
    """mode in {pg, fista, restart}. Returns per-iteration records."""
    zero = {C: np.zeros_like(t) for C, t in q.items()}
    eta = {C: z.copy() for C, z in zero.items()}
    v = {C: z.copy() for C, z in zero.items()}
    t = 1.0
    restart_iters = []
    rows = []

    for k in range(max_iter):
        d, z = dual_value(solver, q, v, T)
        new_eta = {C: np.clip(v[C] - z[C], 0.0, None) for C in q}

        dot = sum(float(np.sum((v[C] - new_eta[C])
                               * (new_eta[C] - eta[C]))) for C in q)
        if mode == "pg":
            t_new, v_new = 1.0, new_eta
        elif mode == "restart" and dot > 0.0:
            t_new, v_new = 1.0, new_eta
            restart_iters.append(k + 1)
        else:
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
            v_new = {C: new_eta[C] + (t - 1.0) / t_new
                     * (new_eta[C] - eta[C]) for C in q}
        eta, v, t = new_eta, v_new, t_new

        d_eta, z_eta = dual_value(solver, q, eta, T)
        rows.append({"iter": k + 1, "d": d_eta, "z": z_eta})
    return rows, restart_iters


def main():
    rng = np.random.default_rng(77)
    out = {}
    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)
        z_ref, z_scs, eps_qp = reference_qp(model, qv)
        d_star = 0.5 * float(np.sum((z_ref - qv) ** 2))

        # tight reference dual for the measured initial radius
        ref_solver = FTJMP(model.cols, model.domain, solver.workload)
        _, _, eta_ref = ref_solver.solve(q, T_QP, rel=1e-12, return_eta=True)
        eta_ref_f = model.flatten(eta_ref)
        R = float(np.linalg.norm(eta_ref_f))

        methods = {}
        for mode in ("pg", "fista", "restart"):
            rows, restart_iters = trace_method(
                FTJMP(model.cols, model.domain, solver.workload), q, T_QP, mode)
            curves = []
            for r in rows:
                zf = model.flatten(r["z"])
                curves.append({
                    "iter": r["iter"],
                    "dual_gap": max(d_star - r["d"], 0.0),
                    "primal_dist": float(np.linalg.norm(zf - z_ref)),
                })
            methods[mode] = {"curve": curves, "restart_iters": restart_iters}

        # segment structure and S_m for the restarted method
        ri = methods["restart"]["restart_iters"]
        bounds = [0] + ri
        seg = [bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)]
        seg.append(MAX_ITER - (bounds[-1] if bounds[-1] else 0))
        s_m = sum((ell + 1) ** 2 for ell in seg)
        methods["restart"]["segments"] = seg
        methods["restart"]["S_m"] = int(s_m)
        methods["restart"]["theoretical_gap_bound"] = 8.0 * R ** 2 / s_m
        methods["restart"]["theoretical_dist_bound"] = 4.0 * R / np.sqrt(s_m)
        out[name] = {"eps_qp": eps_qp, "R": R, "methods": methods}

    resdir = HERE / "results"
    with open(resdir / "restart_ablation.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    for name, r in out.items():
        m = r["methods"]
        def final(mode, key):
            return m[mode]["curve"][-1][key]
        print(f"== {name} (R={r['R']:.2f}) ==")
        for mode in ("pg", "fista", "restart"):
            print(f"  {mode:8s} final gap={final(mode,'dual_gap'):.3e} "
                  f"dist={final(mode,'primal_dist'):.3e}")
        print("  restart segments=", m["restart"]["segments"],
              "S_m=", m["restart"]["S_m"])
    print("saved results/restart_ablation.json")


if __name__ == "__main__":
    main()
