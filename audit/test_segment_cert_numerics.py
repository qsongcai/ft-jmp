import math

from segment_cert_numerics import segment_certificate_scalars


def test_feasible_positive_complementarity_term_matches_radii():
    result = segment_certificate_scalars(
        rho=0.0,
        h_sq=0.0,
        eta_dot_z=4.0,
        eta_dot_z0=1.0,
    )

    assert result["b_raw"] == 4.0
    assert result["b_reported"] == 4.0
    assert result["b_clipped"] is False
    assert result["C_seg"] == math.sqrt(4.0)
    assert result["C_current"] == math.sqrt(4.0)
    assert result["G_seg"] == math.sqrt(8.0)
    assert result["certificate_warnings"] == ""


def test_negative_raw_inner_product_is_retained_before_clip():
    result = segment_certificate_scalars(
        rho=0.0,
        h_sq=0.0,
        eta_dot_z=-2.0,
        eta_dot_z0=0.0,
    )

    assert result["b_raw"] == -2.0
    assert result["b_reported"] == 0.0
    assert result["b_clipped"] is True
    assert result["b_clip_magnitude"] == 2.0
    assert result["denominator_num_raw"] == -4.0
    assert result["denominator_clip_magnitude"] == 4.0
    warnings = result["certificate_warnings"].split(";")
    assert "negative_raw_b_eta" in warnings
    assert "negative_denominator_numerator" in warnings


def test_segment_ordering_holds_for_random_nonnegative_quantities():
    for rho, h_sq, eta_z, eta_z0 in [
        (0.0, 0.0, 0.0, 3.0),
        (1e-8, 100.0, 2.0, 5.0),
        (0.7, 13.0, 0.0, 4.0),
        (3.2, 1.5, 8.0, 1.0),
    ]:
        result = segment_certificate_scalars(
            rho=rho,
            h_sq=h_sq,
            eta_dot_z=eta_z,
            eta_dot_z0=eta_z0,
        )
        assert result["C_seg"] <= result["C_current"] + result[
            "certificate_order_tol"
        ]
        assert result["C_seg"] <= result["G_seg"] + result[
            "certificate_order_tol"
        ]
        assert "cseg_above_denominator_radius" not in result[
            "certificate_warnings"
        ]
        assert "cseg_above_gap_radius" not in result["certificate_warnings"]
