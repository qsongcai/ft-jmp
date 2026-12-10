"""Track the six certificate residuals across the dual iterations.

This reproduces the FTJMP.solve update exactly (including the gradient-mapping
restart), but instead of stopping on the internal primal criterion it runs a
fixed number of iterations and records the normalized KKT residuals at regular
intervals. It answers two questions on a large workload:

  1. which of the six normalized residuals is the dominant one, and
  2. does it keep decreasing toward the threshold, or does it settle at a
     floating-point floor.

Usage: python3 monitor_cert.py K [max_iter] [every]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

from ftjmp.solver import FTJMP  # noqa: E402
from cert_matrixfree import certify  # noqa: E402
from loans_transcript import run_loans_transcript  # noqa: E402


def main():
    K = int(sys.argv[1])
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 100

    tr = run_loans_transcript(1.0, 1001, K=K)
    solver = FTJMP(tr["cols"], tr["domain"], tr["workload"])
    y = tr["ivw"]
    T = tr["T"]

    eta = {C: np.zeros_like(y[C]) for C in solver.workload}
    v = {C: np.zeros_like(y[C]) for C in solver.workload}
    t = 1.0
    ay = solver.adjoint(y)

    def x_from_eta(point):
        ad = solver.adjoint(point)
        x = {}
        for S in solver.blocks:
            x[S] = np.array([T]) if S == frozenset() else (ad[S] + ay[S]) / solver.w[S]
        return x

    trace = []
    for k in range(max_iter):
        x = x_from_eta(v)
        grad = solver.forward(x)
        new_eta = {C: np.clip(v[C] - grad[C], 0.0, None) for C in solver.workload}

        dot = sum(np.sum((v[C] - new_eta[C]) * (new_eta[C] - eta[C]))
                  for C in solver.workload)
        if dot > 0:
            t_new = 1.0
            v_new = new_eta
        else:
            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
            v_new = {C: new_eta[C] + (t - 1.0) / t_new
                     * (new_eta[C] - eta[C]) for C in solver.workload}
        eta, v, t = new_eta, v_new, t_new

        if (k + 1) % every == 0 or k == 0:
            z = solver.forward(x_from_eta(eta))
            rep = certify(solver, z, y, eta, T, 1e-7)
            entry = {"iter": k + 1, "max": rep["max_normalized_residual"],
                     "six": rep["normalized_residuals"]}
            trace.append(entry)
            print(json.dumps(entry))

    out = HERE / "results" / f"monitor_cert_K{K}.json"
    with open(out, "w") as f:
        json.dump({"K": K, "max_iter": max_iter, "trace": trace}, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
