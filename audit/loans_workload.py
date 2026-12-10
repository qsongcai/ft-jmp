"""Loans workload selection: first K tables of workload_1 ordered by
(cell count, original index), returned in the original order.

The upstream GReM checkout supplies the domain and the 4096-table base
workload. Its location is taken from AIM_DADERP_PATH and falls back to a
sibling directory of the repository. Both JSON files can be overridden with
FTJMP_LOANS_DOMAIN and FTJMP_LOANS_WORKLOAD.
"""
import json
import os
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("AIM_DADERP_PATH", HERE.parents[1] / "tens_daderp"))
DOMAIN_FILE = Path(os.environ.get("FTJMP_LOANS_DOMAIN",
                                  UPSTREAM / "data" / "clean" / "loans_domain.json"))
WORKLOAD_FILE = Path(os.environ.get("FTJMP_LOANS_WORKLOAD",
                                    UPSTREAM / "data" / "workloads" / "loans" / "workload_1.json"))

domain = json.load(open(DOMAIN_FILE))
base = json.load(open(WORKLOAD_FILE))
assert len(base) == 4096


def cell_count(tab):
    return prod(domain[a] for a in tab)


def loans_workload(K):
    indexed = list(enumerate(base))
    indexed.sort(key=lambda x: (cell_count(x[1]), x[0]))
    selected = indexed[:K]
    selected.sort(key=lambda x: x[0])  # restore the original order
    return [frozenset(t) for _, t in selected]


if __name__ == "__main__":
    for K in (128, 512, 1024):
        w = loans_workload(K)
        sizes = [cell_count(t) for t in w]
        print("K=%d tables=%d cells=%d per-table cells min/max=%d/%d"
              % (K, len(w), sum(sizes), min(sizes), max(sizes)))
