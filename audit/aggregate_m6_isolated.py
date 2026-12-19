"""Aggregate process-isolated M6 FT-JMP/Star/Auxiliary result JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ORIGINAL_CWD = Path.cwd()

from m6_real_transcript_qp import FIELDS  # noqa: E402


def load_selected(path: Path, method: str) -> dict:
    data = json.loads(path.read_text())
    if method == "ftjmp":
        row = dict(data["ft"])
        row.setdefault("method", "FTJMP")
        row.setdefault("selected", True)
        row.setdefault("attempt_index", 0)
        row.setdefault("n_attempts", 1)
        row.setdefault("qp_solver", "matrix_free")
        return row
    selected = dict(data["methods"][method]["selected"])
    selected.setdefault("method", method)
    selected.setdefault("selected", True)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--sizes", type=int, nargs="*", default=[64, 128, 256])
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = ORIGINAL_CWD / input_dir
    rows = []
    for K in args.sizes:
        stem = f"m6_k{K}_eps{args.epsilon}_seed{args.seed}"
        for method, suffix in (
            ("ftjmp", "ftjmp"),
            ("star_qp", "star_qp"),
            ("auxiliary_qp", "auxiliary_qp"),
        ):
            path = input_dir / f"{stem}_{suffix}.json"
            if not path.exists():
                print(f"missing {path.name}")
                continue
            row = load_selected(path, method)
            row["K"] = K
            row["epsilon"] = args.epsilon
            row["seed"] = args.seed
            rows.append({key: row.get(key, "") for key in FIELDS})

    csv_path = input_dir / "m6_isolated_summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {csv_path}")
    print(
        "| K | Method | Solver | Setup s | Selected solve s | "
        "Method wall s | Peak RSS MiB | Norm. eq. | Norm. z diff | "
        "Obj. rel. diff | Pass |"
    )
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for row in rows:
        def fmt(key, spec=".4g"):
            value = row.get(key, "")
            if value in ("", None):
                return ""
            try:
                return format(float(value), spec)
            except (TypeError, ValueError):
                return str(value)

        print(
            f"| {row['K']} | {row['method']} | {row['qp_solver']} | "
            f"{fmt('build_s')} | {fmt('solve_s')} | "
            f"{fmt('method_wall_s')} | {fmt('peak_rss_mib', '.1f')} | "
            f"{fmt('normalized_equality', '.3e')} | "
            f"{fmt('normalized_z_diff_vs_ft', '.3e')} | "
            f"{fmt('objective_relative_diff_vs_ft', '.3e')} | "
            f"{row['passed_equivalence']} |"
        )


if __name__ == "__main__":
    main()
