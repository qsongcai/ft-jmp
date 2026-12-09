"""End-to-end four-method comparison on one dataset, budget, and seed.

Builds the AIM+GReM transcript through audit/newds_transcript.py and runs the
four-method comparison in memory. This avoids the frozenset-key serialization
that a plain JSON transcript would require.

Usage:
    python run_four_methods.py DATASET EPSILON SEED
Example:
    python run_four_methods.py titanic 1.0 1001
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "audit"))
sys.path.insert(0, HERE)

from newds_transcript import run_newds  # noqa: E402
from four_methods import compare  # noqa: E402


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: python run_four_methods.py DATASET EPSILON SEED")
    dataset, epsilon, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    transcript = run_newds(dataset, epsilon, seed)
    result = compare(transcript)

    print(f"dataset={dataset} epsilon={epsilon} seed={seed} iters={result['iters']}")
    for method, metrics in result["utility"].items():
        print(f"  {method:8s} mean_l1={metrics['mean_l1']:.6f}")
    for method, overlap in result["overlap"].items():
        print(f"  {method:8s} max_overlap={max(overlap):.3e}")


if __name__ == "__main__":
    main()
