"""Regression test for full intersections in the matrix-free KKT verifier."""

import numpy as np

from cert_matrixfree import certify


class NestedWorkloadSolver:
    """Minimal solver interface used by certify for a nested A and AB workload."""

    def _ord_C(self, clique):
        return list(clique)

    def adjoint(self, residual):
        # The constructed q=z and eta=0 residual is zero. Return one free block
        # so the nonempty-block stationarity loop has its expected shape.
        return {frozenset({"A"}): np.zeros(1)}


def run_case(large_table):
    solver = NestedWorkloadSolver()
    small = np.array([1.0, 1.0])
    large = np.asarray(large_table, dtype=float)
    z = {("A",): small, ("A", "B"): large}
    q = {key: value.copy() for key, value in z.items()}
    eta = {key: np.zeros_like(value) for key, value in z.items()}
    return certify(solver, z, q, eta, T=2.0, threshold=1e-7)


def main():
    valid = run_case([[0.5, 0.5], [0.5, 0.5]])
    assert valid["passed"], valid
    assert valid["max_overlap_error"] <= 1e-14, valid

    invalid = run_case([[0.6, 0.6], [0.4, 0.4]])
    assert invalid["max_overlap_error"] > 0.19, invalid
    assert not invalid["passed"], invalid
    assert invalid["normalized_residuals"]["overlap"] > 1e-7, invalid

    print("nested full-intersection overlap check: passed")
    print(f"valid overlap residual={valid['max_overlap_error']:.3e}")
    print(f"invalid overlap residual={invalid['max_overlap_error']:.3e}")


if __name__ == "__main__":
    main()
