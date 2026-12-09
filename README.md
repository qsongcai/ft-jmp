# FT-JMP: Fixed-Total Joint Euclidean Projection for AIM+GReM Marginals

FT-JMP is a post-processing step for the marginal tables produced by the
AIM+GReM adaptive mechanism. Inverse-variance weighting (IVW) reconstructs
overlap-consistent tables but does not enforce non-negativity, so the output
can contain negative counts. Repairing each table independently on its simplex
restores non-negativity yet breaks the overlap consistency that IVW already
provides.

FT-JMP models the repair as a joint Euclidean projection under three
constraints: cell-wise non-negativity, a per-table fixed total, and
marginalization-based overlap consistency. The feasible set is the local
polytope of the fully saturated region graph, so the contribution is an exact,
matrix-free solver on a known feasible set, not a new privacy mechanism. The
solver is a restarted dual accelerated proximal gradient (APG) method on a
per-attribute Helmert zero-sum basis, and an independent KKT verifier checks
the result without calling the solver.

## Repository layout

```
ftjmp/                  core package: matrix-free solver, Helmert basis, metrics
experiments/            four-method drivers, including an end-to-end runner
audit/                  independent verification and analysis scripts
  results/              evidence tables and the figures generated from them
data/                   ready-to-use encoded datasets, checksums, download script
results/                measured transcripts consumed by the analysis scripts
```

## Quick start

```bash
pip install -r requirements.txt
python data/download_data.py        # verify committed data checksums
make test                           # five regression scenarios with KKT checks
```

## Reproduction

The repository is organized in tiers. The first three are fully self-contained
and use only the committed data and results.

1. Correctness. Five regression scenarios, then an independent high-precision
   QP reference built with CLARABEL and SCS.

   ```bash
   make test
   make qp
   ```

   Expected: every scenario reports `PASS`, and the matrix-free solution
   agrees with both QP solvers to within $10^{-11}$ to $10^{-14}$ with the same
   active set.

2. Utility and scaling on committed measurements.

   ```bash
   make analysis
   ```

   Expected: the paired utility table and the honest scaling figure are
   regenerated. Per-iteration time and memory fits give $R^2=0.969$ and
   $0.983$, and total solve time follows a power law with exponent about
   $1.083$. The single stable reversal, Salary at $\varepsilon=1$, is reported.

3. Same-hardware resource benchmark. Four methods across four graph structures
   and three sizes, each in a separate subprocess.

   ```bash
   make benchmark
   ```

   Expected: 48 runs with zero failures, written to
   `audit/results/method_comparison.csv`. Dykstra hits the iteration cap on
   cyclic and star graphs.

4. End-to-end transcript. Regenerating the DP IVW transcript from raw data
   needs the upstream public GReM implementation,
   [tens_daderp](https://github.com/Miguel-Fuentes/tens_daderp).

   ```bash
   export AIM_DADERP_PATH=/path/to/tens_daderp
   make e2e DATASET=titanic EPSILON=1.0 SEED=1001
   ```

## Evidence map

| Manuscript claim | Reproduction entry | Output |
|---|---|---|
| Solver returns the defined projection | `make qp` | `audit/results/qp_reference_comparison.csv` |
| Feasibility and KKT residuals | `make test` | console PASS, `audit/results/certificate_residuals.csv` |
| Paired $L_1$ differences and intervals | `make analysis` | `audit/results/paired_utility_summary.csv` |
| Negative mass and no clean threshold | `audit/negative_mass.py` | `audit/results/negative_mass.csv` |
| Honest scaling and resource use | `make analysis`, `make benchmark` | `audit/results/figures/`, `method_comparison.csv` |

## Honest limitations

FT-JMP guarantees feasibility and overlap consistency, not the lowest marginal
$L_1$ error in every finite instance. Salary at the medium budget is a stable
reversal, and tight-budget large workloads can also favor per-table simplex
repair. On cyclic graphs the local polytope is larger than the global marginal
polytope, so a global realizability certificate is not automatic. The
post-processing spends no additional privacy budget and does not access the raw
records.
