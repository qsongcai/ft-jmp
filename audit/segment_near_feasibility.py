"""Near-feasibility decomposition for the segment distance certificate.

This script reads archived Loans segment JSON files and separates the two
terms in the denominator certificate:

    C^2 = 2(1+rho)b/(2+rho) + rho h^2/(2+rho).

It also checks a two-cell sharpness example with eta=0 and b=0.  The example
shows that rho -> 0 does not imply C_seg/C -> 1 even though both radii tend to
zero in absolute value.  No solver is rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = HERE / "results" / "t3plus_segment_20261220"
DEFAULT_OUTPUT_CSV = (
    DEFAULT_INPUT_DIR / "segment_near_feasibility_decomposition.csv"
)


def two_cell_example(total: float = 100.0, delta: float = 0.01) -> dict:
    """Return exact quantities for q=(-delta, T+delta), eta=0."""
    if total <= 0 or delta <= 0:
        raise ValueError("total and delta must be positive")

    rho = 2.0 * delta / total
    h = (total + 2.0 * delta) / math.sqrt(2.0)
    a = rho * h / (1.0 + rho)
    b = 0.0

    # The positive quadratic root is a when b=0.
    c_seg = 0.5 * (a + math.sqrt(a * a + 4.0 * b))
    c_den = math.sqrt(rho * h * h / (2.0 + rho))
    projection_distance = math.sqrt(2.0) * delta
    ratio_from_rho = math.sqrt(rho * (2.0 + rho)) / (1.0 + rho)

    return {
        "T": total,
        "delta": delta,
        "rho": rho,
        "h": h,
        "a": a,
        "b": b,
        "C_seg": c_seg,
        "C": c_den,
        "Cseg_over_C": c_seg / c_den,
        "ratio_formula": ratio_from_rho,
        "projection_distance": projection_distance,
    }


def loans_decomposition(input_dir: Path) -> list[dict]:
    paths = sorted(
        input_dir.glob("t3plus_loans_K*.json"),
        key=lambda p: int(p.stem.rsplit("K", 1)[1]),
    )
    if not paths:
        raise SystemExit(f"No t3plus_loans_K*.json files in {input_dir}")

    rows = []
    for path in paths:
        data = json.loads(path.read_text())
        rho = float(data.get("rho_segment", data["rho_eta"]))
        h = float(data["h_uniform_distance"])
        b = float(data.get("b_reported", data.get("b_raw", 0.0)))
        c_current = float(data.get("C_current", data["C"]))
        c_seg = float(data["C_seg"])

        b_term = 2.0 * (1.0 + rho) * b / (2.0 + rho)
        h_term = rho * h * h / (2.0 + rho)
        c_squared = c_current * c_current
        denominator_residual = c_squared - (b_term + h_term)

        rows.append({
            "K": data["K"],
            "rho": rho,
            "h": h,
            "b": b,
            "C_current": c_current,
            "C_seg": c_seg,
            "Cseg_over_C": c_seg / c_current,
            "b_term": b_term,
            "rho_h2_term": h_term,
            "b_term_share": b_term / c_squared,
            "rho_h2_term_share": h_term / c_squared,
            "denominator_identity_residual": denominator_residual,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    example = two_cell_example()
    assert math.isclose(
        example["C_seg"], example["projection_distance"], rel_tol=1e-12
    )
    assert math.isclose(
        example["Cseg_over_C"], example["ratio_formula"], rel_tol=1e-12
    )
    assert example["Cseg_over_C"] < 0.03

    rows = loans_decomposition(args.input_dir)
    for row in rows:
        if abs(row["denominator_identity_residual"]) > 1e-7:
            raise AssertionError(
                f"denominator identity failed for K={row['K']}: "
                f"{row['denominator_identity_residual']}"
            )
    write_csv(args.output_csv, rows)

    print("two-cell example:")
    print(
        f"rho={example['rho']:.3e} C_seg={example['C_seg']:.6f} "
        f"C={example['C']:.6f} ratio={example['Cseg_over_C']:.6f}"
    )
    print(f"wrote {len(rows)} Loans rows to {args.output_csv}")
    for row in rows:
        print(
            f"K={row['K']:4d} rho={row['rho']:.3e} "
            f"Cseg/C={row['Cseg_over_C']:.3f} "
            f"rho_h2_share={row['rho_h2_term_share']:.3f}"
        )


if __name__ == "__main__":
    main()
