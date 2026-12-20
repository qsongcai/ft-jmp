"""Regression checks for normalized certificate summary values."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from summarize_certificate_ratios import collect_rows


def main():
    rows = collect_rows()
    by_source = {row["source"]: row for row in rows}

    initial = by_source["m5_initial_dirty"]
    clean = by_source["m5_clean_f8d8d77"]
    assert abs(initial["Cseg_over_norm"] - 2.3235324175760286e-3) < 1e-12
    assert abs(clean["Cseg_over_norm"] - 2.5312900766107658e-3) < 1e-12
    assert 0.54 < initial["Cseg_over_C"] < 0.55
    assert 0.54 < clean["Cseg_over_C"] < 0.55

    k64 = by_source["certificate_rerun:t3plus_loans_K64"]
    assert k64["Cseg_over_C"] < 0.071
    assert k64["Cseg_over_norm"] < 1.2e-5

    historical = by_source["historical_t3plus_no_segment_fields"]
    assert historical["C_seg"] is None
    assert historical["C_current"] > 1900.0

    for row in rows:
        if row["C_seg"] is not None:
            assert row["C_seg"] <= row["C_current"] + 1e-7
            assert row["C_seg"] <= row["G_seg"] + 1e-7

    print("certificate ratio summary check: passed")


if __name__ == "__main__":
    main()
