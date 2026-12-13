"""Probe with cached region graph: per-iteration wall time on one 1024 transcript."""
import json
import time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)

from mbi import Domain, LinearMeasurement, DatavectorQuery
import mbi.approximate_oracles as AO
from mbi.marginal_loss import from_linear_measurements

# --- monkeypatch: cache build_graph keyed by the clique tuple ---
_cache = {}
_orig_build = AO.build_graph
def cached_build(domain, cliques):
    key = tuple(cliques)
    if key not in _cache:
        _cache[key] = _orig_build(domain, cliques)
    return _cache[key]
AO.build_graph = cached_build

from mbi.approximate_oracles import ApproxMirrorDescent

import os
STEM = os.environ.get("PROBE_STEM", "loans_K1024_eps1.0_seed1001")
meta = json.load(open(f"transcripts/{STEM}.json"))
arrs = np.load(f"transcripts/{STEM}.npz")
domain = Domain.fromdict(meta["domain"])
meas = [
    LinearMeasurement(arrs[f"ivw_{i}"].astype(float), tuple(t["clique"]),
                      stddev=1.0, query=DatavectorQuery())
    for i, t in enumerate(meta["tables"])
]
loss = from_linear_measurements(meas, domain)
L = float(loss.lipschitz)
T = meta["T"]
ss = 2.0 / (L * T)
print(f"tables={meta['n_tables']} L={L:g} T={T:.1f} ss={ss:.3g}", flush=True)

est = ApproxMirrorDescent(stepsize=ss, oracle_iters=1)
ts = []
def cb(mu):
    ts.append(time.perf_counter())

t0 = time.perf_counter()
out = est.estimate(domain, loss, known_total=T, iters=5, callback_fn=cb)
print(f"total wall={time.perf_counter()-t0:.1f}s", flush=True)
for i, t in enumerate(ts):
    prev = t0 if i == 0 else ts[i - 1]
    print(f"iter {i+1}: {t-prev:.2f}s", flush=True)
