"""Exact-arithmetic checks for the joint segment endpoint bound.

The theorem is deterministic convex geometry.  These tests use only the
fixed-total simplex case, where the affine set is the hyperplane with sum T
and the full feasible set is the nonnegative simplex.
"""

import math
import random


def simplex_projection(vector, total):
    """Euclidean projection onto {x >= 0, sum(x) = total}."""
    u = sorted(vector, reverse=True)
    cumulative = 0.0
    rho = 0
    theta = 0.0
    for i, value in enumerate(u, start=1):
        cumulative += value
        candidate = (cumulative - total) / i
        if value - candidate > 0.0:
            rho = i
            theta = candidate
    if rho == 0:
        raise RuntimeError("invalid simplex projection test instance")
    return [max(value - theta, 0.0) for value in vector]


def segment_quantities(q, eta, total):
    """Return x, y, z*, a, b, and C_seg for one fixed-total table."""
    d = len(q)
    z0 = [total / d] * d
    shift = (total - sum(q) - sum(eta)) / d
    x = [q_i + eta_i + shift for q_i, eta_i in zip(q, eta)]

    rho = 0.0
    for x_i in x:
        if x_i < 0.0:
            rho = max(rho, (-x_i) * d / total)

    y = [(x_i + rho * z0_i) / (1.0 + rho) for x_i, z0_i in zip(x, z0)]
    z_star = simplex_projection(q, total)

    a = math.sqrt(sum((x_i - y_i) ** 2 for x_i, y_i in zip(x, y)))
    b = sum(eta_i * y_i for eta_i, y_i in zip(eta, y))
    c_seg = 0.5 * (a + math.sqrt(a * a + 4.0 * b))
    return x, y, z_star, a, b, c_seg


def l2_distance(u, v):
    return math.sqrt(sum((u_i - v_i) ** 2 for u_i, v_i in zip(u, v)))


def test_random_endpoints_and_saved_residual():
    rng = random.Random(20261220)
    tolerance = 1e-9

    for _ in range(5000):
        d = rng.choice([2, 3, 8, 32])
        total = 100.0
        scale = rng.choice([0.01, 1.0, 20.0])
        q = [rng.gauss(0.0, scale) for _ in range(d)]
        eta_scale = rng.choice([0.0, 0.2, 1.0, 5.0])
        eta = [max(0.0, rng.gauss(0.0, eta_scale)) for _ in range(d)]

        x, y, z_star, _, _, c_seg = segment_quantities(q, eta, total)
        dx = l2_distance(x, z_star)
        dy = l2_distance(y, z_star)

        assert dx <= c_seg + tolerance
        assert dy <= c_seg + tolerance

        # A serialized or additionally repaired point has a measured
        # displacement from the exact segment point and receives +delta_post.
        perturbation = [rng.gauss(0.0, 0.01) for _ in range(d)]
        z_saved = [y_i + e_i for y_i, e_i in zip(y, perturbation)]
        delta_post = l2_distance(z_saved, y)
        assert l2_distance(z_saved, z_star) <= c_seg + delta_post + tolerance


def test_two_cell_sharp_example_release_endpoint():
    total = 100.0
    delta = 0.01
    q = [-delta, total + delta]
    eta = [0.0, 0.0]

    x, y, z_star, a, b, c_seg = segment_quantities(q, eta, total)

    assert b == 0.0
    assert math.isclose(a, math.sqrt(2.0) * delta, rel_tol=1e-12)
    assert math.isclose(c_seg, math.sqrt(2.0) * delta, rel_tol=1e-12)
    assert math.isclose(l2_distance(x, z_star), c_seg, rel_tol=1e-12)
    assert math.isclose(l2_distance(y, z_star), 0.0, abs_tol=1e-12)


def main():
    test_random_endpoints_and_saved_residual()
    test_two_cell_sharp_example_release_endpoint()
    print("joint segment release-bound checks: passed")


if __name__ == "__main__":
    main()
