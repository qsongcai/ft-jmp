"""Regression checks for near-feasibility segment-certificate claims."""

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from segment_near_feasibility import loans_decomposition, two_cell_example


def main():
    small = two_cell_example(delta=0.01)
    assert math.isclose(small["b"], 0.0, abs_tol=1e-15)
    assert math.isclose(
        small["C_seg"], small["projection_distance"], rel_tol=1e-12
    )
    assert math.isclose(
        small["Cseg_over_C"],
        math.sqrt(2.0 * small["rho"]),
        rel_tol=2e-3,
    )
    assert small["Cseg_over_C"] < 0.03

    rows = loans_decomposition(
        HERE / "results" / "t3plus_segment_20261220"
    )
    k64 = next(row for row in rows if row["K"] == 64)
    assert k64["Cseg_over_C"] < 0.071
    assert k64["rho_h2_term_share"] > 0.99
    for row in rows:
        assert abs(row["denominator_identity_residual"]) < 1e-7

    print("near-feasibility segment check: passed")


if __name__ == "__main__":
    main()
