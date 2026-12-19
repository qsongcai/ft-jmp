"""Summarize the R7 Dykstra/FISTA/restarted-APG ablation.

For K=128,256,512 this script combines:
  fixed: archived no-momentum/no-restart Dykstra run;
  fista: R7 FISTA-only run;
  apg:   R7 instrumented adaptive-restart run.

It writes a machine-readable CSV and LaTeX rows.  A missing 1e-3 certificate
crossing is never interpolated or replaced by terminal time.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KS = (128, 256, 512)
METHODS = (
    ("fixed", "Dykstra", ""),
    ("fista", "FISTA without restart", "_r7"),
    ("apg", "FISTA with adaptive restart", "_r7"),
)
THRESHOLD = "cert_le_0.001"


def load(k: int, method: str, suffix: str) -> dict:
    path = RESULTS / f"dykstra_accuracy_K{k}_{method}{suffix}.json"
    with path.open() as f:
        return json.load(f)


def crossing_1e3(run: dict) -> tuple[str, str]:
    crossing = run.get("cert_first_crossing", {}).get(THRESHOLD)
    if crossing is not None:
        return f"{crossing['elapsed_s']:.1f}", str(crossing["iter"])

    # Report the finest archived certificate threshold that was crossed.
    best_label = None
    best = None
    for label, value in run.get("cert_first_crossing", {}).items():
        if value is None:
            continue
        level = float(label.replace("cert_le_", ""))
        if best is None or level < best:
            best = level
            best_label = label
    if best_label is None:
        return "not crossed", ""
    item = run["cert_first_crossing"][best_label]
    return (
        f"not crossed; first {best:g} at {item['elapsed_s']:.1f} s",
        str(item["iter"]),
    )


def exit_label(run: dict) -> str:
    mapping = {
        "certified": "KKT pass",
        "certified_at_cap": "KKT pass at cap",
        "time_cap": "time cap",
        "iter_cap": "iteration cap",
        "kkt_fail": "KKT fail",
    }
    return mapping.get(run.get("stop_reason"), run.get("stop_reason", "unknown"))


def format_sci(x: float | None) -> str:
    if x is None:
        return "--"
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def main() -> None:
    rows = []
    tex_lines = []
    for k in KS:
        for method, label, suffix in METHODS:
            run = load(k, method, suffix)
            t1e3, cross_iter = crossing_1e3(run)
            restarts = run.get("restart_count", 0 if method != "apg" else None)
            if restarts is None:
                raise RuntimeError(f"Missing restart_count for K={k} {method}")
            row = {
                "K": k,
                "method": label,
                "source_file": f"dykstra_accuracy_K{k}_{method}{suffix}.json",
                "iters": run["iters"],
                "restarts": restarts,
                "wall_s": run["wall_s"],
                "iter_compute_s": run.get("iter_compute_s"),
                "checkpoint_eval_s": run.get("checkpoint_eval_s"),
                "cert_1e-3": t1e3,
                "cert_1e-3_iter": cross_iter,
                "final_kkt": run["kkt"]["max_normalized_residual"],
                "final_bound_ratio": run["C_over_normz"],
                "exit": exit_label(run),
                "stop_reason": run["stop_reason"],
            }
            rows.append(row)
            tex_lines.append(
                f"{k} & {label} & {row['iters']:,} & {restarts} & "
                f"{row['wall_s']:.1f} & {t1e3} & "
                f"${format_sci(row['final_kkt'])}$ & "
                f"${format_sci(row['final_bound_ratio'])}$ & {row['exit']} \\\\"
            )

    csv_path = RESULTS / "r7_restart_three_method_summary.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    tex_path = RESULTS / "r7_restart_three_method_rows.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")

    for row in rows:
        print(
            f"K={row['K']:3d} {row['method']:31s} "
            f"it={row['iters']:5d} restart={row['restarts']:2d} "
            f"wall={row['wall_s']:8.1f} t1e-3={row['cert_1e-3']} "
            f"kkt={row['final_kkt']:.2e} bound={row['final_bound_ratio']:.2e} "
            f"{row['exit']}"
        )
    print(f"saved {csv_path}")
    print(f"saved {tex_path}")


if __name__ == "__main__":
    main()
