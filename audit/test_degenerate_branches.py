"""Degenerate coordinate and zero-total branch checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from cert_matrixfree import certify  # noqa: E402
from ftjmp.solver import FTJMP  # noqa: E402


def test_single_cardinality_attribute_has_no_free_block():
    cols = ["A"]
    domain = {"A": 1}
    workload = [frozenset({"A"})]
    solver = FTJMP(cols, domain, workload)

    assert solver.blocks == [frozenset()]
    q = {workload[0]: np.array([10.0])}
    z, iterations, eta = solver.solve(q, 10.0, rel=1e-10, return_eta=True)

    assert iterations >= 0
    assert z[workload[0]].shape == (1,)
    assert float(z[workload[0]].sum()) == 10.0

    report = certify(solver, z, q, eta, 10.0, threshold=1e-8)
    assert report["certificate_type"] == "kkt"
    assert report["stationarity_residual"] == 0.0
    assert report["passed"]


def test_zero_total_uses_direct_feasibility_certificate():
    cols = ["A", "B"]
    domain = {"A": 2, "B": 2}
    workload = [frozenset({"A"}), frozenset({"B"})]
    solver = FTJMP(cols, domain, workload)
    q = {
        frozenset({"A"}): np.array([[-3.0], [3.0]]),
        frozenset({"B"}): np.array([[1.0, -1.0]]),
    }
    z, iterations, eta = solver.solve(q, 0.0, return_eta=True)

    assert iterations == 0
    for C in workload:
        assert np.all(z[C] == 0.0)
        assert np.all(eta[C] == 0.0)

    report = certify(solver, z, q, eta, 0.0, threshold=1e-8)
    assert report["certificate_type"] == "direct_feasibility"
    assert report["stationarity_residual"] is None
    assert report["passed"]


def main():
    test_single_cardinality_attribute_has_no_free_block()
    test_zero_total_uses_direct_feasibility_certificate()
    print("degenerate branch checks: passed")


if __name__ == "__main__":
    main()
