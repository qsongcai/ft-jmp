import numpy as np

import release_repair_audit as audit


def test_validate_release_accepts_exact_small_table():
    tables = {"C": np.array([5.0, 5.0])}
    result = audit.validate_release(
        tables, cols=["a"], n=10, T=10.0,
        overlap_tol=1e-8, total_rel_tol=1e-8,
    )

    assert result["release_accepted"] is True
    assert result["release_failure_reasons"] == ""
    assert result["negative_cells_after"] == 0
    assert result["total_error_after"] == 0.0
    assert result["total_error_rel"] == 0.0


def test_validate_release_reports_all_final_failures():
    original_overlap_max = audit.overlap_max
    try:
        audit.overlap_max = lambda tables, cols, n: 2.0e-8
        tables = {"C": np.array([-1.0e-12, 9.0])}
        result = audit.validate_release(
            tables, cols=["a"], n=10, T=10.0,
            overlap_tol=1e-8, total_rel_tol=1e-8,
        )
    finally:
        audit.overlap_max = original_overlap_max

    assert result["release_accepted"] is False
    reasons = result["release_failure_reasons"].split(";")
    assert "negative_cells_after_final_clip" in reasons
    assert "overlap_tolerance_exceeded" in reasons
    assert "total_tolerance_exceeded" in reasons
    assert result["total_error_rel"] > 0.0


def test_zero_total_gate_requires_zero_cells():
    result = audit.validate_release(
        {"C": np.zeros(3)}, cols=["a"], n=1, T=0.0
    )
    assert result["release_accepted"] is True

    rejected = audit.validate_release(
        {"C": np.array([1e-7, 0.0, 0.0])}, cols=["a"], n=1, T=0.0
    )
    assert rejected["release_accepted"] is False
    assert "total_tolerance_exceeded" in rejected["release_failure_reasons"]
