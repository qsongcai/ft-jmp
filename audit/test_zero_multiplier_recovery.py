"""Eq. (9) identity recovery at eta=0 on a feasible released collection."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT

sys.path.insert(0, str(ROOT))

from ftjmp.solver import FTJMP


def main():
    rng = np.random.default_rng(20261219)
    cols = ["A", "B", "C"]
    domain = {"A": 2, "B": 3, "C": 2}
    workload = [
        frozenset({"A", "B"}),
        frozenset({"A", "C"}),
        frozenset({"B", "C"}),
    ]
    total = 100.0

    joint = total * rng.dirichlet(np.ones(12)).reshape(2, 3, 2)
    q = {}
    for clique in workload:
        axes = tuple(i for i, attr in enumerate(cols) if attr not in clique)
        q[clique] = joint.sum(axis=axes)

    solver = FTJMP(cols, domain, workload)
    aq = solver.adjoint(q)
    x = {}
    for block in solver.blocks:
        if block == frozenset():
            x[block] = np.array([total])
        else:
            x[block] = aq[block] / solver.w[block]
    recovered = solver.forward(x)

    error = max(
        float(np.max(np.abs(recovered[clique] - q[clique])))
        for clique in workload
    )
    assert error < 1e-10, error
    print("zero-multiplier feasible recovery check: passed")
    print(f"max reconstruction error={error:.3e}")


if __name__ == "__main__":
    main()
