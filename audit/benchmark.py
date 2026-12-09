"""Driver: fair measured resource benchmark on identical hardware.

All four methods run on the same inputs, under the same stopping tolerance,
across four graph structures and three sizes. Every number is measured in a
separate subprocess. Large-scale matrix-free scaling is reported separately by
scaling_analysis.py on the real Loans measurements.
"""
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import AUDIT_RESULTS

AUDIT_DIR = os.path.dirname(os.path.abspath(__file__))
METHODS = ["FTJMP", "CLARABEL", "OSQP", "DYKSTRA"]
STRUCTURES = ["chain", "star", "cyclic", "disconnected"]
MEASURED_ATTR = [4, 6, 8]


def run_worker(structure, n_attr, method, timeout=300):
    cmd = [sys.executable, os.path.join(AUDIT_DIR, "benchmark_worker.py"),
           structure, str(n_attr), method]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=timeout)
        if out.returncode != 0:
            return None, out.stderr.strip()[-200:]
        return json.loads(out.stdout), None
    except (subprocess.TimeoutExpired, MemoryError) as exc:
        return None, str(exc)


def main():
    rows, errors = [], []

    # (1) measured ladder, all methods
    for structure in STRUCTURES:
        for n_attr in MEASURED_ATTR:
            for method in METHODS:
                res, err = run_worker(structure, n_attr, method)
                if res is None:
                    errors.append((structure, n_attr, method, err))
                    continue
                res["kind"] = "measured"
                rows.append(res)

    fields = ["kind", "structure", "n_attr", "method", "status", "cells",
              "iters", "build_s", "solve_s", "total_wall_s", "per_iter_ms",
              "peak_mib", "equality_residual", "nonneg_violation", "objective"]
    os.makedirs(AUDIT_RESULTS, exist_ok=True)
    with open(AUDIT_RESULTS / "method_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})

    print(f"collected {len(rows)} measured runs; {len(errors)} failures")
    for e in errors:
        print("  FAIL", e)
    print("saved method_comparison.csv")


if __name__ == "__main__":
    main()
