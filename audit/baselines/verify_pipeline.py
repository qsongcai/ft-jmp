"""Independent audit of the 54-output reproduction pipeline.

Checks, per K=64 transcript:
  A. transcript self-consistency: shapes match domain sizes, totals/n/T.
  B. overlap criterion matches the FT-JMP formal postprocess function exactly.
  E. acceptance CSV is numerically healthy (no NaN/Inf, totals track T).
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import ROOT
sys.path.insert(0, str(ROOT))

from ftjmp.postprocess import overlap_discrepancies as formal_overlap

HERE = Path(__file__).resolve().parent
TD = HERE / "transcripts"
RES = HERE / "results" / "acceptance_K64_v2.csv"


def mine_overlap(tables_tuple, cols, n):
    """Same logic as run_approx_pgm.overlap_discrepancies, tuple keys."""
    out = []
    keys = list(tables_tuple.keys())
    for i in range(len(keys)):
        for k in range(i + 1, len(keys)):
            C, Cp = keys[i], keys[k]
            J = frozenset(C) & frozenset(Cp)
            if not J or len(J) > 2:
                continue

            def st(tab, C):
                axes = tuple(j for j, a in enumerate(
                    sorted(C, key=lambda x: cols.index(x))) if a not in J)
                return tab.sum(axis=axes) if axes else tab
            out.append(float(np.abs(st(tables_tuple[C], C)
                                    - st(tables_tuple[Cp], Cp)).sum()) / n)
    return np.array(out)


def check_transcript(stem):
    meta = json.load(open(TD / f"{stem}.json"))
    arrs = np.load(TD / f"{stem}.npz")
    cols, domain, n, T = meta["cols"], meta["domain"], meta["n"], meta["T"]
    issues = []

    ivw_f, ivw_t = {}, {}
    for i, t in enumerate(meta["tables"]):
        C = tuple(t["clique"])
        shape = tuple(t["shape"])
        vec = arrs[f"ivw_{i}"].astype(float)
        tab = vec.reshape(shape)
        # A1. shape matches domain sizes in cols order
        expect = tuple(domain[a] for a in sorted(C, key=lambda x: cols.index(x)))
        if shape != expect:
            issues.append(f"shape mismatch {C}: {shape} vs {expect}")
        if vec.size != np.prod(shape):
            issues.append(f"size mismatch {C}")
        if not np.isfinite(vec).all():
            issues.append(f"non-finite ivw {C}")
        ivw_f[frozenset(C)] = tab
        ivw_t[C] = tab

    # A2. totals
    totals = np.array([a.sum() for a in ivw_t.values()])
    if not np.allclose(totals, T, rtol=1e-6, atol=1e-3):
        issues.append(f"total spread: min {totals.min():.3f} max {totals.max():.3f} T {T:.3f}")

    # B. formal vs mine overlap on the IVW input
    ov_formal = formal_overlap(ivw_f, cols, n)
    ov_mine = mine_overlap(ivw_t, cols, n)
    if len(ov_formal) != len(ov_mine):
        issues.append(f"pair count formal {len(ov_formal)} vs mine {len(ov_mine)}")
    else:
        if not np.allclose(ov_formal, ov_mine, rtol=1e-12, atol=1e-15):
            issues.append("overlap arrays differ between formal and mine")

    print(f"{stem}: tables={len(ivw_t)} pairs={len(ov_formal)} "
          f"IVW overlap max={ov_formal.max():.3e} mean={ov_formal.mean():.3e} "
          f"tot[min,max]=[{totals.min():.2f},{totals.max():.2f}] T={T:.2f}")
    return issues


def check_csv():
    rows = list(csv.DictReader(open(RES)))
    print(f"\nCSV rows={len(rows)}")
    bad = []
    by_cfg = {}
    for r in rows:
        for k in ("max_overlap", "max_total_deviation", "min_cell", "mean_total"):
            if not np.isfinite(float(r[k])):
                bad.append((r["epsilon"], r["seed"], r["iters"], k, "non-finite"))
        by_cfg.setdefault((r["epsilon"], r["seed"]), []).append(float(r["max_overlap"]))
        if float(r["max_overlap"]) <= 1e-7:
            bad.append((r["epsilon"], r["seed"], r["iters"], "overlap", "passed unexpectedly"))
    print("configs:", len(by_cfg), "iters per cfg:",
          sorted({len(v) for v in by_cfg.values()}))
    allov = [float(r["max_overlap"]) for r in rows]
    print(f"overlap min={min(allov):.4f} median={np.median(allov):.4f} max={max(allov):.4f}")
    if bad:
        print("ISSUES:", bad)
    else:
        print("CSV numerical health: OK, no NaN/Inf, no unexpected pass")
    return bad


if __name__ == "__main__":
    stems = [p.stem for p in sorted(TD.glob("loans_K64_*.json"))]
    all_issues = []
    for s in stems:
        all_issues += check_transcript(s)
    bad = check_csv()
    print("\n=== TRANSCRIPT ISSUES ===")
    print("\n".join(all_issues) if all_issues else "none")
    sys.exit(1 if all_issues or bad else 0)
