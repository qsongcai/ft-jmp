"""Numerical diagnostics for feasible-segment certificate calculations.

The exact-arithmetic ordering is ``C_seg <= C_current`` and
``C_seg <= G_seg``.  Floating-point cancellation can underestimate a numerator
or inner product; taking the minimum of several computed radii does not repair
that corruption.  This module keeps raw pre-clip quantities and reports
ordering violations as warnings instead of treating ``min`` as a safeguard.
"""

from __future__ import annotations

import math
from typing import Dict


NEGATIVE_B_CLIP_TOL = 1e-8
ORDER_ATOL = 1e-12
ORDER_RTOL = 1e-10


def segment_certificate_scalars(
    *,
    rho: float,
    h_sq: float,
    eta_dot_z: float,
    eta_dot_z0: float,
    negative_b_clip_tol: float = NEGATIVE_B_CLIP_TOL,
    order_atol: float = ORDER_ATOL,
    order_rtol: float = ORDER_RTOL,
) -> Dict[str, float | bool | str]:
    """Compute segment radii while retaining cancellation diagnostics."""
    rho = float(rho)
    h_sq = float(h_sq)
    eta_dot_z = float(eta_dot_z)
    eta_dot_z0 = float(eta_dot_z0)

    h = math.sqrt(max(h_sq, 0.0))
    b_raw = (eta_dot_z + rho * eta_dot_z0) / (1.0 + rho)

    # The square-root domain clip is not evidence that the exact value is zero.
    b_clip_magnitude = max(0.0, -b_raw)
    b_is_negative = b_raw < 0.0
    b_near_zero_clip = (
        -negative_b_clip_tol <= b_raw < 0.0
    )
    b_reported = max(b_raw, 0.0)

    a_repair = rho / (1.0 + rho) * h

    # This is the numerator of the main-text denominator radius:
    # C^2 = [2(1+rho)b + rho*h^2] / (2+rho).
    denominator_num_raw = (
        2.0 * (1.0 + rho) * b_raw + rho * h_sq
    )
    denominator_clip_magnitude = max(0.0, -denominator_num_raw)
    denominator_num_reported = max(denominator_num_raw, 0.0)

    c_current_sq = denominator_num_reported / (2.0 + rho)
    c_current = math.sqrt(max(c_current_sq, 0.0))
    c_seg = 0.5 * (
        a_repair
        + math.sqrt(max(a_repair * a_repair + 4.0 * b_reported, 0.0))
    )
    g_seg = a_repair + math.sqrt(
        max(a_repair * a_repair + 2.0 * b_reported, 0.0)
    )

    cseg_minus_c = c_seg - c_current
    cseg_minus_g = c_seg - g_seg
    order_scale = max(1.0, c_current, c_seg, g_seg)
    order_tol = order_atol + order_rtol * order_scale

    warnings = []
    values_are_finite = all(
        math.isfinite(x)
        for x in (
            rho,
            h_sq,
            eta_dot_z,
            eta_dot_z0,
            b_raw,
            denominator_num_raw,
            a_repair,
            c_current,
            c_seg,
            g_seg,
        )
    )
    if not values_are_finite:
        warnings.append("nonfinite_certificate_input_or_output")
    if b_is_negative:
        warnings.append("negative_raw_b_eta")
    if denominator_num_raw < 0.0:
        warnings.append("negative_denominator_numerator")
    if cseg_minus_c > order_tol:
        warnings.append("cseg_above_denominator_radius")
    if cseg_minus_g > order_tol:
        warnings.append("cseg_above_gap_radius")

    return {
        "h_uniform_distance": h,
        "b_raw": b_raw,
        "b_reported": b_reported,
        "b_clipped": b_is_negative,
        "b_near_zero_clip": b_near_zero_clip,
        "b_clip_magnitude": b_clip_magnitude,
        "a_repair": a_repair,
        "denominator_num_raw": denominator_num_raw,
        "denominator_num_reported": denominator_num_reported,
        "denominator_clip_magnitude": denominator_clip_magnitude,
        "C_current": c_current,
        "C_seg": c_seg,
        "G_seg": g_seg,
        "C_best_diagnostic": min(c_current, c_seg, g_seg),
        "cseg_minus_C": cseg_minus_c,
        "cseg_minus_G": cseg_minus_g,
        "certificate_order_tol": order_tol,
        "certificate_warnings": ";".join(warnings),
    }
