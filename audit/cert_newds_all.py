"""新数据集全量证书：3 数据集 × 3 eps × 10 种子，canonical FTJMP 返回 eta，
矩阵无关 certify，记录证书与 mean L1，增量落盘。"""
import os
import sys
import pickle
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# point at the upstream GReM checkout (overridable for another location)
os.environ.setdefault(
    "AIM_DADERP_PATH",
    os.path.join(os.path.dirname(ROOT), "tens_daderp"))

import numpy as np
from newds_transcript import run_newds, DATASETS
from ftjmp.solver import FTJMP
from cert_matrixfree import certify

NAMES = list(DATASETS.keys())
EPS = [0.1, 1.0, 4.0]
SEEDS = list(range(1001, 1011))
THRESHOLD = 1e-7
PKL = os.path.join(HERE, "results", "cert_newds_all.pkl")


def main():
    records = []
    if os.path.exists(PKL):
        records = pickle.load(open(PKL, "rb"))
    done = {(r["name"], r["epsilon"], r["seed"]) for r in records}

    t0 = time.time()
    for name in NAMES:
        for eps in EPS:
            for seed in SEEDS:
                if (name, eps, seed) in done:
                    continue
                tr = run_newds(name, eps, seed)
                cols, n, T = tr["cols"], tr["n"], tr["T"]
                solver = FTJMP(cols, tr["domain"], tr["workload"])
                z, iters, eta = solver.solve(
                    tr["ivw"], T, rel=1e-9, return_eta=True)
                report = certify(solver, z, tr["ivw"], eta, T, THRESHOLD)

                # mean L1 against the real counts, for cross-checking
                mean_l1 = float(np.mean([
                    np.abs(z[C] - tr["true"][C]).sum() / n
                    for C in tr["workload"]]))
                rec = {
                    "name": name, "epsilon": eps, "seed": seed, "n": n,
                    "T": T, "K": tr["K"], "iters": iters,
                    "mean_l1": round(mean_l1, 6),
                    "passed": report["passed"],
                    "max_normalized_residual":
                        report["max_normalized_residual"],
                    "max_total_error": report["max_total_error"],
                    "max_overlap_error": report["max_overlap_error"],
                    "max_nonneg_violation": report["max_nonneg_violation"],
                    "max_dual_violation": report["max_dual_violation"],
                    "complementarity_residual":
                        report["complementarity_residual"],
                    "stationarity_residual": report["stationarity_residual"],
                }
                records.append(rec)
                pickle.dump(records, open(PKL, "wb"))
                print("%s eps=%s seed=%d iters=%d passed=%s "
                      "maxres=%.2e (%.0fs)"
                      % (name, eps, seed, iters, rec["passed"],
                         rec["max_normalized_residual"],
                         time.time() - t0), flush=True)

    n_pass = sum(1 for r in records if r["passed"])
    print("完成 %d 组，证书通过 %d/%d，耗时 %.1fs"
          % (len(records), n_pass, len(records), time.time() - t0))


if __name__ == "__main__":
    main()
