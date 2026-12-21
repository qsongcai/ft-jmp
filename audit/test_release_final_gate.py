import numpy as np

import release_repair_audit as audit


def test_validate_release_accepts_exact_small_table():
    tables = {"C": np.array([5.0, 5.0])}
    result = audit.validate_release(
        tables, cols=["a"], T=10.0,
        overlap_tol=1e-8, total_rel_tol=1e-8,
    )

    assert result["release_accepted"] is True
    assert result["release_failure_reasons"] == ""
    assert result["negative_cells_after"] == 0
    assert result["overlap_l1_after"] == 0.0
    assert result["overlap_gate_scale"] == 10.0
    assert result["overlap_gate_after"] == 0.0
    assert result["total_error_after"] == 0.0
    assert result["total_error_rel"] == 0.0


def test_validate_release_reports_all_final_failures():
    original_overlap_l1_max = audit.overlap_l1_max
    try:
        # T=10 scale is 10, so raw L1 2e-7 gives gate score 2e-8.
        audit.overlap_l1_max = lambda tables, cols: 2.0e-7
        tables = {"C": np.array([-1.0e-12, 9.0])}
        result = audit.validate_release(
            tables, cols=["a"], T=10.0,
            overlap_tol=1e-8, total_rel_tol=1e-8,
        )
    finally:
        audit.overlap_l1_max = original_overlap_l1_max

    assert result["release_accepted"] is False
    reasons = result["release_failure_reasons"].split(";")
    assert "negative_cells_after_final_clip" in reasons
    assert "overlap_tolerance_exceeded" in reasons
    assert "total_tolerance_exceeded" in reasons
    assert result["overlap_gate_after"] > 1e-8
    assert result["total_error_rel"] > 0.0


def test_release_gate_scale_does_not_use_record_count():
    tables = {
        frozenset({"a", "b"}): np.array([[5.0, 5.0], [5.0, 5.0]]),
        frozenset({"a"}): np.array([10.0, 10.0]),
    }
    first = audit.validate_release(tables, ["a", "b"], T=20.0)
    second = audit.validate_release(tables, ["a", "b"], T=20.0)

    assert first["overlap_gate_after"] == second["overlap_gate_after"] == 0.0
    assert first["release_accepted"] is True


def test_zero_total_gate_requires_zero_cells():
    result = audit.validate_release(
        {"C": np.zeros(3)}, cols=["a"], T=0.0
    )
    assert result["release_accepted"] is True
    assert result["overlap_gate_scale"] == 1.0

    rejected = audit.validate_release(
        {"C": np.array([1e-7, 0.0, 0.0])}, cols=["a"], T=0.0
    )
    assert rejected["release_accepted"] is False
    assert "total_tolerance_exceeded" in rejected["release_failure_reasons"]


if __name__ == "__main__":
    test_validate_release_accepts_exact_small_table()
    test_validate_release_reports_all_final_failures()
    test_release_gate_scale_does_not_use_record_count()
    test_zero_total_gate_requires_zero_cells()
    print("final release gate checks: passed")
