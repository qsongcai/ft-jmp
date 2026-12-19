"""KKT verifier must retain violations in one block when other blocks are clean."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT

sys.path.insert(0, str(ROOT))

from cert_matrixfree import certify
from ftjmp.solver import FTJMP


def main():
    cols = ["A", "B", "C"]
    domain = {"A": 2, "B": 2, "C": 2}
    workload = [frozenset({"A", "B"}), frozenset({"A", "C"})]
    total = 100.0

    z = {
        workload[0]: np.full((2, 2), total / 4.0),
        workload[1]: np.full((2, 2), total / 4.0),
    }
    q = {C: a.copy() for C, a in z.items()}
    eta = {C: np.zeros_like(a) for C, a in z.items()}

    z[workload[0]][0, 0] = -2.0
    eta[workload[1]][1, 1] = -3.0

    report = certify(FTJMP(cols, domain, workload), z, q, eta, total)

    assert abs(report["max_nonneg_violation"] - 2.0) < 1e-12, report
    assert abs(report["max_dual_violation"] - 3.0) < 1e-12, report
    print("KKT cross-block violation aggregation check: passed")
    print(
        "max_nonneg_violation="
        f"{report['max_nonneg_violation']:.3e}, "
        "max_dual_violation="
        f"{report['max_dual_violation']:.3e}"
    )


if __name__ == "__main__":
    main()
