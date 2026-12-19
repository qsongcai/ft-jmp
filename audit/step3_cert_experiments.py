"""Step 3 experiments for FT-JMP (2026-12-16).

Two experiment groups, run on the production matrix-free code path with an
independent high-precision QP reference (CLARABEL, cross-checked with SCS):

  E1 distance-certificate validity and tightness at intermediate dual points,
     including infeasible points, across scenarios S1-S6.
  E2 comparison of four stopping rules: pmove+feasibility, six KKT residuals,
     T3 distance certificate, and feasibility repair plus primal-dual gap.

The certificate is a theorem about the exact projection. The reference QP is
only a high-accuracy numerical approximation, so results are reported as a
numerical consistency check, with the CLARABEL/SCS disagreement used as an
empirical reference reliability measure epsilon_QP.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import cvxpy as cp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from explicit_model import ExplicitModel  # noqa: E402
from cert_matrixfree import certify  # noqa: E402
from qp_reference import scenarios  # noqa: E408

THRESH = 1e-7


# ----------------------------------------------------------------------
# Primal reconstruction and the T3+ certificate at any dual point
# ----------------------------------------------------------------------
def x_from_eta(solver, ay, point, T):
    ad = solver.adjoint(point)
    x = {}
    for S in solver.blocks:
        if S == frozenset():
            x[S] = np.array([T])
        else:
            x[S] = (ad[S] + ay[S]) / solver.w[S]
    return x


def uniform_point(solver, T):
    xuni = {}
    for S in solver.blocks:
        if S == frozenset():
            xuni[S] = np.array([T])
        else:
            xuni[S] = np.zeros(solver.block_shape[S])
    return solver.forward(xuni)


def cert_info(solver, ay, point, T, model):
    x = x_from_eta(solver, ay, point, T)
    z = solver.forward(x)
    zf = model.flatten(z)
    zcf = model.flatten(uniform_point(solver, T))
    eta_f = model.flatten(point)

    rho = 0.0
    for C in solver.workload:
        n_c = z[C].size
        neg = float(np.maximum(-z[C], 0.0).max())
        rho = max(rho, neg * n_c / T)

    eta_z = float(eta_f @ zf)
    eta_zcirc = float(eta_f @ zcf)
    negative_distance_sq = float(np.sum((zcf - zf) ** 2))
    eta_zcirc_term = rho * eta_zcirc
    distance_term = 0.5 * rho * negative_distance_sq
    numerator_raw = eta_z + eta_zcirc_term + distance_term
    numerator_clip_magnitude = max(0.0, -numerator_raw)
    numerator = max(numerator_raw, 0.0)
    denominator = 1.0 + rho / 2.0
    c_tight = float(np.sqrt(numerator / denominator))
    c_old = float(np.sqrt(numerator))
    return {
        "C": c_tight,
        "C_old": c_old,
        "rho": rho,
        "zf": zf,
        "feasible": bool((zf >= -1e-9).all()),
        "eta_z": eta_z,
        "rho_eta_zcirc": eta_zcirc_term,
        "rho_half_distance_sq": distance_term,
        "negative_distance_sq": negative_distance_sq,
        "denominator": denominator,
        "numerator_raw": float(numerator_raw),
        "numerator_reported": float(numerator),
        "numerator_clip_magnitude": float(numerator_clip_magnitude),
        "numerator_clipped": bool(numerator_raw < 0.0),
        "eta_norm": float(np.linalg.norm(eta_f)),
        "eta_max": float(np.max(np.abs(eta_f))),
        "z_norm": float(np.linalg.norm(zf)),
    }


# ----------------------------------------------------------------------
# Independent QP reference
# ----------------------------------------------------------------------
def reference_qp(model, qv):
    z = cp.Variable(model.d)
    base = [model.A @ z == model.b, z >= 0]

    p1 = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(z - qv)), base)
    p1.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12,
             tol_feas=1e-12)
    z_cl = np.array(z.value)

    z2 = cp.Variable(model.d)
    p2 = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(z2 - qv)),
                    [model.A @ z2 == model.b, z2 >= 0])
    p2.solve(solver=cp.SCS, eps=1e-10, max_iters=200000)
    z_scs = np.array(z2.value)

    eps_qp = float(np.linalg.norm(z_cl - z_scs))
    return z_cl, z_scs, eps_qp


# ----------------------------------------------------------------------
# Traced dual APG, mirroring FTJMP.solve exactly (adaptive restart)
# ----------------------------------------------------------------------
def apg(solver, q, T, model, every=50, test_fn=None,
        record_iters=None, max_iter=20000):
    ay = solver.adjoint(q)
    zero = {C: np.zeros_like(q[C]) for C in solver.workload}
    eta = {C: z.copy() for C, z in zero.items()}
    v = {C: z.copy() for C, z in zero.items()}
    t = 1.0
    prev_mu = None
    trace = []
    t0 = time.perf_counter()
    final_info = None

    for k in range(max_iter):
        x = x_from_eta(solver, ay, v, T)
        grad = solver.forward(x)
        new_eta = {C: np.clip(v[C] - grad[C], 0.0, None)
                   for C in solver.workload}

        dot = sum(float(np.sum((v[C] - new_eta[C])
                               * (new_eta[C] - eta[C])))
                  for C in solver.workload)
        if dot > 0.0:
            t_new, v_new = 1.0, new_eta
        else:
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
            v_new = {C: new_eta[C] + (t - 1.0) / t_new
                     * (new_eta[C] - eta[C]) for C in solver.workload}
        eta, v, t = new_eta, v_new, t_new
        kn = k + 1

        if record_iters and kn in record_iters:
            info = cert_info(solver, ay, eta, T, model)
            trace.append((kn, info))

        stop = False
        if test_fn and kn % every == 0:
            mu = solver.forward(x_from_eta(solver, ay, eta, T))
            stop, metric = test_fn(kn, eta, mu, prev_mu)
            if stop:
                final_info = metric
            prev_mu = mu
        if stop:
            break

    elapsed = time.perf_counter() - t0
    return eta, kn, trace, elapsed, ay


# ----------------------------------------------------------------------
# Scenario setup
# ----------------------------------------------------------------------
def build_scenario(entry):
    name, cols, dom, wl, q = entry
    model = ExplicitModel(cols, dom, wl, T_QP)
    solver = FTJMP(cols, dom, wl)
    qv = model.flatten(q)
    return name, model, solver, q, qv


T_QP = 100.0


def perturb_q(q, workload, T):
    """Return a copy with a zero-sum perturbation on the first table.

    The perturbation is distribution-adaptive so it always creates a negative
    cell at a fixed depth. The smallest cell is driven to -0.30T and the same
    amount is added to the largest cell, keeping the table total unchanged.
    """
    out = {C: arr.copy() for C, arr in q.items()}
    target = sorted(workload, key=lambda C: sorted(C))[0]
    v = out[target].reshape(-1)
    k_min, k_max = int(np.argmin(v)), int(np.argmax(v))
    amount = float(v[k_min]) + 0.30 * T
    v[k_min] -= amount
    v[k_max] += amount
    return out


def experiment_one(name, solver, q, T, model, qv, z_ref, eps_qp):
    record = {1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1500, 3000}
    _, kn, trace, _, ay = apg(solver, q, T, model, test_fn=None,
                              record_iters=record, max_iter=3000)
    rows = []
    for it, info in trace:
        err = float(np.linalg.norm(info["zf"] - z_ref))
        bound = info["C"]
        ratio = bound / err if err > 1e-12 else np.nan
        valid_raw = bool(err <= bound + 1e-9)
        valid_adj = bool(err <= bound + eps_qp + 1e-9)
        # empirical T3+ tightening factor vs the theoretical 1/sqrt(1+rho/2)
        if info["C_old"] > 1e-300:
            factor = bound / info["C_old"]
            factor_th = 1.0 / np.sqrt(1.0 + info["rho"] / 2.0)
            factor_gap = abs(factor - factor_th)
        else:
            factor, factor_th, factor_gap = 1.0, 1.0, 0.0
        rows.append({"iter": it, "actual_error": err, "cert_bound": bound,
                     "old_bound": info["C_old"], "ratio": ratio,
                     "rho": info["rho"], "feasible": info["feasible"],
                     "tightening_factor": factor,
                     "factor_theoretical": factor_th,
                     "factor_gap": factor_gap,
                     "valid": valid_raw, "valid_with_eps_qp": valid_adj})
    return rows, eps_qp


# ----------------------------------------------------------------------
# The four stopping rules for experiment two
# ----------------------------------------------------------------------
def stop_pmove(rel):
    def fn(kn, eta, mu, prev_mu):
        if prev_mu is None:
            return False, None
        scale = max(float(np.abs(mu[C]).max()) for C in mu) + 1.0
        feas = min(float(mu[C].min()) for C in mu)
        pmove = max(float(np.abs(mu[C] - prev_mu[C]).max()) for C in mu)
        stop = bool(pmove <= rel * scale and feas >= -rel * scale)
        return stop, {"pmove": pmove, "feas": feas}
    return fn


def stop_kkt(solver, q, T):
    def fn(kn, eta, mu, prev_mu):
        rep = certify(solver, mu, q, eta, T, THRESH)
        return bool(rep["max_normalized_residual"] <= THRESH), rep
    return fn


def stop_distance(solver, ay, T, model, target):
    def fn(kn, eta, mu, prev_mu):
        info = cert_info(solver, ay, eta, T, model)
        return bool(info["C"] <= target), info
    return fn


def stop_repair_gap(solver, ay, T, model, rel):
    zcf = model.flatten(uniform_point(solver, T))

    def fn(kn, eta, mu, prev_mu):
        info = cert_info(solver, ay, eta, T, model)
        zf = info["zf"]
        rho = info["rho"]
        z_rep = (zf + rho * zcf) / (1.0 + rho)
        d_eta = (0.5 * np.sum((zf - model.flatten(q_global)) ** 2)
                 - model.flatten(eta) @ zf)
        f_rep = 0.5 * np.sum((z_rep - model.flatten(q_global)) ** 2)
        gap = f_rep - d_eta
        scale = 1.0 + float(np.abs(z_rep).max())
        norm_gap = gap / scale
        return bool(norm_gap <= rel), {"norm_gap": norm_gap,
                                       "z_rep": z_rep}
    return fn


q_global = None


def stopping_summary(name, solver, q, T, model, qv, z_ref, eps_qp, rule):
    eta_final, kn, trace, elapsed, ay = apg(solver, q, T, model,
                                            test_fn=rule, max_iter=20000)
    info = cert_info(solver, ay, eta_final, T, model)
    err = float(np.linalg.norm(info["zf"] - z_ref))
    constr_resid = float(np.maximum(-info["zf"], 0).max())
    return {"rule": name, "iterations": kn, "time_s": elapsed,
            "actual_distance": err, "constraint_residual": constr_resid,
            "rho": info["rho"], "cert_bound": info["C"]}


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    rng = np.random.default_rng(77)
    out_e1, out_e1_inf, out_e2 = {}, {}, {}
    global q_global

    for entry in scenarios(rng):
        name, model, solver, q, qv = build_scenario(entry)
        q_global = q
        z_ref, z_scs, eps_qp = reference_qp(model, qv)

        # E1 (canonical input)
        rows, _ = experiment_one(name, solver, q, T_QP, model, qv,
                                 z_ref, eps_qp)
        out_e1[name] = {"eps_qp": eps_qp, "rows": rows,
                        "all_valid": all(r["valid_with_eps_qp"] for r in rows)}

        # E1 infeasible variant: controlled zero-sum negative perturbation
        q_inf = perturb_q(q, solver.workload, T_QP)
        qv_inf = model.flatten(q_inf)
        z_ref_inf, _, eps_inf = reference_qp(model, qv_inf)
        inf_solver = FTJMP(model.cols, model.domain, solver.workload)
        inf_rows, _ = experiment_one(name, inf_solver, q_inf, T_QP, model,
                                    qv_inf, z_ref_inf, eps_inf)
        out_e1_inf[name] = {"eps_qp": eps_inf, "rows": inf_rows,
                            "all_valid": all(r["valid_with_eps_qp"]
                                            for r in inf_rows)}

        # E2: rebuild a fresh solver per rule so runs are independent
        scale_ref = 1.0 + float(np.abs(z_ref).max())
        target_dist = THRESH * scale_ref
        rules = [
            ("pmove+feasibility", stop_pmove(THRESH)),
            ("six KKT residuals", stop_kkt(solver, q, T_QP)),
            ("T3 distance cert",
             stop_distance(solver, solver.adjoint(q), T_QP, model,
                           target_dist)),
            ("repair+primal-dual gap",
             stop_repair_gap(solver, solver.adjoint(q), T_QP, model,
                             THRESH)),
        ]
        rule_rows = []
        for rname, rule in rules:
            fresh = FTJMP(model.cols, model.domain, solver.workload)
            rule_rows.append(stopping_summary(rname, fresh, q, T_QP, model,
                                              qv, z_ref, eps_qp, rule))
        out_e2[name] = rule_rows

    resdir = HERE / "results"
    resdir.mkdir(exist_ok=True)
    with open(resdir / "step3_cert_experiments.json", "w") as f:
        json.dump({"E1": out_e1, "E1_infeasible": out_e1_inf,
                   "E2": out_e2}, f, indent=2,
                  default=float, ensure_ascii=False)

    for name in out_e1:
        print("=" * 70)
        print(name, "| E1 all valid:", out_e1[name]["all_valid"],
              "eps_qp=%.2e" % out_e1[name]["eps_qp"])
        for r in out_e1[name]["rows"]:
            ratio = "n/a" if np.isnan(r["ratio"]) else "%.2f" % r["ratio"]
            print("  it=%4d err=%.3e bound=%.3e ratio=%s rho=%.3e feas=%s"
                  % (r["iter"], r["actual_error"], r["cert_bound"], ratio,
                     r["rho"], r["feasible"]))
        print("  infeasible variant | all valid:",
              out_e1_inf[name]["all_valid"])
        for r in out_e1_inf[name]["rows"]:
            ratio = "n/a" if np.isnan(r["ratio"]) else "%.2f" % r["ratio"]
            fac = "%.3f/%.3f" % (r["tightening_factor"],
                                 r["factor_theoretical"])
            print("  it=%4d err=%.3e bound=%.3e ratio=%s rho=%.3e factor=%s"
                  % (r["iter"], r["actual_error"], r["cert_bound"], ratio,
                     r["rho"], fac))
        print("  -- stopping rules --")
        for r in out_e2[name]:
            print("  %-22s it=%5d t=%.3fs dist=%.3e resid=%.3e"
                  % (r["rule"], r["iterations"], r["time_s"],
                     r["actual_distance"], r["constraint_residual"]))
    print("\nsaved", resdir / "step3_cert_experiments.json")


if __name__ == "__main__":
    main()
