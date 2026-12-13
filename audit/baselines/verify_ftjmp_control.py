"""False-negative control: run FT-JMP solver on the same K64 transcript and
check our overlap function returns a certificate-scale residual, not the ~1e-3
level seen for the Approx baseline.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import ROOT
sys.path.insert(0, str(ROOT))
from ftjmp.solver import FTJMP
from ftjmp.postprocess import overlap_discrepancies as formal_overlap

HERE = Path(__file__).resolve().parent
STEM = "loans_K64_eps1.0_seed1001"
meta = json.load(open(HERE / "transcripts" / f"{STEM}.json"))
arrs = np.load(HERE / "transcripts" / f"{STEM}.npz")
cols, domain, n, T = meta["cols"], meta["domain"], meta["n"], meta["T"]

y = {}
for i, t in enumerate(meta["tables"]):
    y[frozenset(t["clique"])] = arrs[f"ivw_{i}"].astype(float).reshape(t["shape"])

solver = FTJMP(cols, domain, list(y.keys()))
z, iters = solver.solve(y, T, tol=1e-9, rel=1e-9)
ov = formal_overlap(z, cols, n)
tot = np.array([a.sum() for a in z.values()])
print(f"FT-JMP iters={iters} overlap max={ov.max():.4e} mean={ov.mean():.4e}")
print(f"total min/max=[{tot.min():.3f},{tot.max():.3f}] T={T:.3f} "
      f"max_total_dev={np.max(np.abs(tot-T)):.3e}")
print(f"certificate reference: max_overlap_error=5.09e-11, overlap residual=1.21e-15")
