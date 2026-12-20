"""Regression check for seed-mean paired utility aggregation."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from summarize_paired_rel1e9 import summarize  # noqa: E402


def main():
    records = []
    for dataset in ("nltcs", "salary", "titanic"):
        for epsilon in (0.1, 1.0, 4.0):
            for seed_index in range(10):
                seed = 1001 + seed_index
                simplex = 1.0 + 0.01 * seed_index
                # Deliberately asymmetric values make mean and median differ.
                delta = -0.1 if seed_index == 0 else 0.001 * seed_index
                methods = {}
                for name, value in (
                    ("IVW_affine", simplex + 0.2),
                    ("simplex", simplex),
                    ("radial_uniform_mix", simplex + 0.3),
                    ("FTJMP", simplex + delta),
                ):
                    methods[name] = {
                        "mean_l1": value,
                        "overlap_max": 1e-15,
                    }
                records.append({
                    "dataset": dataset,
                    "epsilon": epsilon,
                    "seed": seed,
                    "n": 100,
                    "T": 100.0,
                    "methods": methods,
                })

    paired, _, provenance = summarize(records, reference=None)
    assert provenance["reference_records_checked"] == 0

    salary_01 = next(
        row for row in paired
        if row["dataset"] == "salary" and row["epsilon"] == 0.1
    )
    expected_delta = (-0.1 + sum(0.001 * i for i in range(1, 10))) / 10
    assert math.isclose(
        salary_01["mean_delta"], expected_delta,
        rel_tol=1e-12, abs_tol=1e-12,
    )
    assert math.isclose(
        salary_01["marginal_mean_delta"], expected_delta,
        rel_tol=1e-12, abs_tol=1e-12,
    )
    assert salary_01["mean_identity_abs_residual"] < 1e-14
    assert salary_01["ft_wins"] == 1

    print("paired mean identity check: passed")


if __name__ == "__main__":
    main()
