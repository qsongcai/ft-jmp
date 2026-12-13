"""Export FT-JMP transcripts (IVW tables) as portable arrays for baseline
reproduction.

One transcript is produced per (epsilon, seed) on the Loans subset. The IVW
marginal tables, the true marginals, the domain, the workload and the record
count are written to a sidecar JSON plus a NumPy archive, so the Approx-PGM
baseline can be run on the identical upstream input without importing the
FT-JMP solver.

Environment (GPU defaults, overridable):
  AIM_DADERP_PATH        upstream tens_daderp checkout
  FTJMP_LOANS_DATA_DIR   reconstructed Loans subset directory
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# Reuse the production transcript builder.
sys.path.insert(0, str(REPO / "audit"))
from loans_transcript import run_loans_transcript  # noqa: E402

OUT = HERE / "transcripts"

EPSILONS = [0.1, 1.0, 4.0]
SEEDS = [1001, 1002]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--epsilon", type=float, nargs="+", default=EPSILONS)
    ap.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for eps in args.epsilon:
        for seed in args.seed:
            tr = run_loans_transcript(eps, seed, K=args.K)
            workload = [sorted(C) for C in tr["workload"]]
            ivw = tr["ivw"]
            true = tr["true"]

            arrays = {}
            tables_meta = []
            for i, C in enumerate(tr["workload"]):
                ivw_tab = ivw[C]
                true_tab = true[C]
                shape = list(ivw_tab.shape)
                arrays[f"ivw_{i}"] = ivw_tab.reshape(-1)
                arrays[f"true_{i}"] = true_tab.reshape(-1)
                tables_meta.append({
                    "clique": sorted(C),
                    "shape": shape,
                })

            meta = {
                "dataset": "loans",
                "K": args.K,
                "epsilon": eps,
                "seed": seed,
                "n": int(tr["n"]),
                "T": float(tr["T"]),
                "cols": tr["cols"],
                "domain": tr["domain"],
                "workload": workload,
                "tables": tables_meta,
                "n_tables": len(workload),
            }

            stem = f"loans_K{args.K}_eps{eps}_seed{seed}"
            npz_path = OUT / f"{stem}.npz"
            json_path = OUT / f"{stem}.json"
            import numpy as np
            np.savez_compressed(npz_path, **arrays)
            with open(json_path, "w") as f:
                json.dump(meta, f, indent=2)
            print(f"saved {npz_path.name} and {json_path.name} "
                  f"({meta['n_tables']} tables, n={meta['n']}, T={meta['T']:.2f})")


if __name__ == "__main__":
    main()
