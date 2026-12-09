"""Four-method comparison on an IVW transcript.

This script is self-contained apart from the input transcript. A transcript is a
dict with keys:
  cols, domain, workload, ivw, T, n, true
where ivw and true are table groups keyed by the frozenset subsets in workload.

Produce the IVW transcript with the upstream AIM+GReM pipeline. The upstream
source path is read from the AIM_DADERP_PATH environment variable, so no
absolute paths are hardcoded here.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ftjmp import FTJMP, simplex_project, clip_only, apply_per_table
from ftjmp.postprocess import utility, overlap_discrepancies


def compare(transcript):
    cols = transcript["cols"]
    n, T = transcript["n"], transcript["T"]
    ivw = transcript["ivw"]

    solver = FTJMP(cols, transcript["domain"], transcript["workload"])
    clip = apply_per_table(ivw, clip_only)
    simp = apply_per_table(ivw, lambda a: simplex_project(a, T))
    ftj, iters = solver.solve(ivw, T)

    methods = {"IVW": ivw, "CLIP": clip, "SIMPLEX": simp, "FTJMP": ftj}
    result = {"iters": iters, "utility": {}, "overlap": {}}
    for name, table in methods.items():
        result["utility"][name] = utility(table, transcript["true"], n)
        result["overlap"][name] = overlap_discrepancies(table, cols, n).tolist()
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python four_methods.py transcript.json")
    transcript = json.load(open(sys.argv[1]))
    print(json.dumps(compare(transcript), indent=2))
