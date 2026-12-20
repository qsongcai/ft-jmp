"""Summarize normalized denominator, segment, and feasible-gap radii.

The script reads archived JSON records only.  It covers the same-batch Loans
K=64--1024 certificate rerun and the two separate K=1660 M5 end-to-end audits.
The historical T3+ K=1660 JSON lacks segment fields and is therefore reported
with empty segment columns rather than mixed with an M5 denominator value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT_CSV = RESULTS / "certificate_ratio_summary.csv"

FIELDS = [
    "source",
    "K",
    "rho",
    "C_current",
    "C_seg",
    "G_seg",
    "z_norm",
    "Cseg_over_C",
    "Cseg_over_norm",
    "Gseg_over_C",
    "delta_rec",
]


def _number(data: dict, *keys: str):
    for key in keys:
        if key in data and data[key] is not None:
            return float(data[key])
    return None


def certificate_row(source: str, data: dict) -> dict:
    c_current = _number(data, "C_current", "C")
    c_seg = _number(data, "C_seg")
    g_seg = _number(data, "G_seg")
    z_norm = _number(data, "z_norm", "norm_z")
    rho = _number(data, "rho_segment", "rho_eta")
    delta = _number(data, "delta_reconstruction_l2", "delta_rec")

    row = {
        "source": source,
        "K": data.get("K", 1660),
        "rho": rho,
        "C_current": c_current,
        "C_seg": c_seg,
        "G_seg": g_seg,
        "z_norm": z_norm,
        "Cseg_over_C": None,
        "Cseg_over_norm": None,
        "Gseg_over_C": None,
        "delta_rec": delta,
    }
    if c_current and c_seg is not None:
        row["Cseg_over_C"] = c_seg / c_current
    if z_norm and c_seg is not None:
        row["Cseg_over_norm"] = c_seg / z_norm
    if c_current and g_seg is not None:
        row["Gseg_over_C"] = g_seg / c_current
    return row


def collect_rows() -> list[dict]:
    rows = []

    loans_dir = RESULTS / "t3plus_segment_20261220"
    for path in sorted(
        loans_dir.glob("t3plus_loans_K*.json"),
        key=lambda p: int(p.stem.rsplit("K", 1)[1]),
    ):
        data = json.loads(path.read_text())
        rows.append(certificate_row(f"certificate_rerun:{path.stem}", data))

    m5_patterns = [
        "m5_k1660_20261219/m5_k1660_*.json",
        "m5_k1660_f8_clean_20261220/m5_k1660_*.json",
    ]
    for pattern in m5_patterns:
        for path in sorted(RESULTS.glob(pattern)):
            if path.name.endswith(".raw-local.json"):
                continue
            data = json.loads(path.read_text())
            if "C_seg" not in data:
                continue
            label = (
                "m5_initial_dirty"
                if "20261219" in str(path)
                else "m5_clean_f8d8d77"
            )
            rows.append(certificate_row(label, data))

    historical = RESULTS / "t3plus_loans_K1660.json"
    if historical.exists():
        data = json.loads(historical.read_text())
        row = certificate_row("historical_t3plus_no_segment_fields", data)
        row["C_seg"] = None
        row["G_seg"] = None
        row["Cseg_over_C"] = None
        row["Cseg_over_norm"] = None
        row["Gseg_over_C"] = None
        rows.append(row)

    return rows


def main() -> None:
    rows = collect_rows()
    if not rows:
        raise SystemExit("No certificate JSON records found")

    for row in rows:
        if row["C_seg"] is not None:
            if row["C_seg"] > row["C_current"] + 1e-7:
                raise AssertionError(f"C_seg exceeds C in {row['source']}")
            if row["G_seg"] is not None and row["C_seg"] > row["G_seg"] + 1e-7:
                raise AssertionError(f"C_seg exceeds G_seg in {row['source']}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} rows to {OUTPUT_CSV}")
    for row in rows:
        ratio = (
            f"{row['Cseg_over_C']:.4f}"
            if row["Cseg_over_C"] is not None
            else "--"
        )
        normalized = (
            f"{row['Cseg_over_norm']:.3e}"
            if row["Cseg_over_norm"] is not None
            else "--"
        )
        print(
            f"{row['source']}: K={row['K']} "
            f"Cseg/C={ratio} Cseg/norm={normalized}"
        )


if __name__ == "__main__":
    main()
