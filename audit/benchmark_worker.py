"""Subprocess worker: run one method on one problem and report resources.

Usage: python benchmark_worker.py STRUCTURE N_ATTR METHOD
"""
import json
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from benchmark_core import make_problem, total_cells, METHODS, T, TOL
from explicit_model import ExplicitModel


def main():
    structure, n_attr, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    cols, domain, workload, tables = make_problem(structure, n_attr)
    cells = total_cells(cols, domain, workload)

    z, iters, build_s, solve_s = METHODS[method](cols, domain, workload, tables)

    # independent primal checks on the returned candidate
    model = ExplicitModel(cols, domain, workload, T)
    qv = model.flatten(tables)
    zf = model.flatten(z)
    res = model.primal_residuals(zf)
    obj = 0.5 * float(np.sum((zf - qv) ** 2))

    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    converged = (res["max_equality_residual"] < TOL
                 and res["max_nonneg_violation"] < TOL)
    out = {
        "structure": structure,
        "n_attr": n_attr,
        "method": method,
        "status": "converged" if converged else "cap_reached",
        "cells": cells,
        "iters": iters,
        "build_s": round(build_s, 5),
        "solve_s": round(solve_s, 5),
        "total_wall_s": round(build_s + solve_s, 5),
        "per_iter_ms": round(1000.0 * solve_s / max(iters, 1), 5),
        "peak_mib": round(peak_mib, 2),
        "equality_residual": res["max_equality_residual"],
        "nonneg_violation": res["max_nonneg_violation"],
        "objective": obj,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
