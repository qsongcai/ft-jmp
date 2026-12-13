"""Check C: mbi Factor axis order and vector alignment against transcript.

Round-trip 1: transcript flat vector -> reshape -> overlap, must match formal.
Round-trip 2: after a 1-step mbi estimate, compare Factor.datavector axis
order and shape with the transcript clique; confirm no permutation.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)

from mbi import Domain, LinearMeasurement, DatavectorQuery
from mbi.approximate_oracles import ApproxMirrorDescent
from mbi.marginal_loss import from_linear_measurements

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paths import ROOT
sys.path.insert(0, str(ROOT))
from ftjmp.postprocess import overlap_discrepancies as formal_overlap

HERE = Path(__file__).resolve().parent
STEM = "loans_K64_eps1.0_seed1001"
meta = json.load(open(HERE / "transcripts" / f"{STEM}.json"))
arrs = np.load(HERE / "transcripts" / f"{STEM}.npz")
cols, domain, n, T = meta["cols"], meta["domain"], meta["n"], meta["T"]

# --- Round-trip 1: transcript reshape alone ---
ivw = {}
for i, t in enumerate(meta["tables"]):
    C = tuple(t["clique"])
    ivw[frozenset(C)] = arrs[f"ivw_{i}"].astype(float).reshape(t["shape"])
ov = formal_overlap(ivw, cols, n)
print(f"RT1 transcript reshape overlap max={ov.max():.3e} (expect ~1e-15)")

# --- mbi domain order ---
mbi_domain = Domain.fromdict(domain)
print("mbi domain attrs:", list(mbi_domain.attributes)[:10], "...")
print("cols order      :", cols[:10], "...")

def cols_order(C):
    return sorted(C, key=lambda a: cols.index(a))

meas = [LinearMeasurement(arrs[f"ivw_{i}"].astype(float), tuple(cols_order(t["clique"])),
                          stddev=1.0, query=DatavectorQuery())
        for i, t in enumerate(meta["tables"])]
print("measurement clique[0]:", tuple(meas[0].clique))
print("transcript stored clique[0]:", tuple(meta["tables"][0]["clique"]))
print("cols_order of it           :", cols_order(meta["tables"][0]["clique"]))
loss = from_linear_measurements(meas, mbi_domain)
est = ApproxMirrorDescent(stepsize=2.0/(loss.lipschitz*T), oracle_iters=1)
out = est.estimate(mbi_domain, loss, known_total=T, iters=1)
f0 = out.project(tuple(cols_order(meta["tables"][0]["clique"])))
print("factor domain.attributes[0]:", list(f0.domain.attributes))

print("\n=== per-clique axis/shape check (first 6) ===")
issues = []
for i, t in enumerate(meta["tables"][:6]):
    C = tuple(t["clique"])
    CO = tuple(cols_order(C))
    shape = tuple(t["shape"])
    fac = out.project(CO)
    mbi_attrs = list(fac.domain.attributes)
    mbi_shape = tuple(fac.domain.shape)
    y = arrs[f"ivw_{i}"].astype(float)
    fv = np.asarray(fac.datavector(), float)
    align = "OK" if (list(CO) == mbi_attrs and mbi_shape == shape) else "MISMATCH"
    if align == "MISMATCH":
        issues.append(C)
    print(f"{align} C={C} CO={CO} mbi_attrs={mbi_attrs} "
          f"shape={shape} mbi_shape={mbi_shape} vlen={len(y)}/{len(fv)}")

# full-set check
for i, t in enumerate(meta["tables"]):
    C = tuple(t["clique"])
    CO = tuple(cols_order(C))
    fac = out.project(CO)
    if list(fac.domain.attributes) != list(CO):
        issues.append(("attr", C))
    if tuple(fac.domain.shape) != tuple(t["shape"]):
        issues.append(("shape", C))

# --- Round-trip 2: mbi output reshape -> overlap ---
out_t = {}
for i, t in enumerate(meta["tables"]):
    C = tuple(t["clique"])
    CO = tuple(cols_order(C))
    fac = out.project(CO)
    out_t[C] = np.asarray(fac.datavector(), float).reshape(t["shape"])
ov2 = formal_overlap({frozenset(k): v for k, v in out_t.items()}, cols, n)
print(f"\nRT2 mbi 1-step output overlap max={ov2.max():.3e}")
print("axis issues:", issues if issues else "none")
