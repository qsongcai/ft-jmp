"""Multi-source overlap aggregation regression test."""

import numpy as np

from cert_matrixfree import certify


class SharedAMarginalSolver:
    def _ord_C(self, clique):
        return list(clique)

    def adjoint(self, residual):
        return {frozenset({"A"}): np.zeros(1)}


def table_with_a_marginal(values):
    # Binary extra attribute B/C/D splits each A row equally into two cells.
    return np.asarray(values, dtype=float).reshape(2, 1) * np.ones((1, 2)) / 2.0


def main():
    solver = SharedAMarginalSolver()
    workload = [("A", "B"), ("A", "C"), ("A", "D")]
    marginals = [
        np.array([0.0, 2.0]),
        np.array([0.1, 1.9]),
        np.array([0.2, 1.8]),
    ]
    z = {
        C: table_with_a_marginal(marginal)
        for C, marginal in zip(workload, marginals)
    }
    q = {C: value.copy() for C, value in z.items()}
    eta = {C: np.zeros_like(value) for C, value in z.items()}

    report = certify(solver, z, q, eta, T=2.0, threshold=1e-7)

    # A first-reference comparison would only see 0.1; the full source range
    # between the two extreme marginals is 0.2.
    assert abs(report["max_overlap_error"] - 0.2) < 1e-12, report
    assert not report["passed"], report

    print("multi-source overlap range check: passed")
    print(f"overlap residual={report['max_overlap_error']:.3e}")


if __name__ == "__main__":
    main()
