"""Single-K Loans matrix-free certificate: fresh subprocess, rel set to
1e-9 to match the six-size table, production solver returns eta, an
independent program performs the matrix-free KKT check, one json per K."""
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import numpy as np
from ftjmp.solver import FTJMP
from cert_matrixfree import certify
from loans_transcript import run_loans_transcript
from loans_workload import cell_count


def main():
    K = int(sys.argv[1])
    eps = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1001
    rel = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-9
    threshold = 1e-7

    tr = run_loans_transcript(eps, seed, K=K)
    total_cells = int(sum(cell_count(C) for C in tr["workload"]))

    t0 = time.time()
    solver = FTJMP(tr["cols"], tr["domain"], tr["workload"])
    build_s = time.time() - t0

    t0 = time.time()
    z, iters, eta = solver.solve(tr["ivw"], tr["T"], rel=rel,
                                 return_eta=True)
    solve_s = time.time() - t0

    t0 = time.time()
    report = certify(solver, z, tr["ivw"], eta, tr["T"], threshold)
    verify_s = time.time() - t0

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "K": K,
        "epsilon": eps,
        "seed": seed,
        "rel": rel,
        "n_tables": len(tr["workload"]),
        "total_cells": total_cells,
        "T": tr["T"],
        "build_s": round(build_s, 4),
        "solve_s": round(solve_s, 4),
        "verify_s": round(verify_s, 4),
        "iters": iters,
        "peak_mib_including_verify": round(peak_mib, 2),
        "threshold": threshold,
        "passed": report["passed"],
        "max_normalized_residual": report["max_normalized_residual"],
        "normalized_residuals": report["normalized_residuals"],
        "max_total_error": report["max_total_error"],
        "max_overlap_error": report["max_overlap_error"],
        "max_nonneg_violation": report["max_nonneg_violation"],
        "max_dual_violation": report["max_dual_violation"],
        "complementarity_residual": report["complementarity_residual"],
        "stationarity_residual": report["stationarity_residual"],
    }
    out_path = os.path.join(HERE, "results", f"cert_loans_K{K}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in
                      ("K", "total_cells", "iters", "solve_s",
                       "peak_mib_including_verify", "passed",
                       "max_normalized_residual")}, indent=2))


if __name__ == "__main__":
    main()
