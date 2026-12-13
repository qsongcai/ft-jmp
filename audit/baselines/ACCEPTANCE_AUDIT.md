# Baseline acceptance audit: 48 runs and 54 outputs

This document records the statistical definition, acceptance criterion, and
measured results for the two baseline counters in the manuscript. All numbers
below are produced by the scripts in this directory and stored in
`audit/results/`; nothing is taken from an unaudited earlier run.

Environment: mbi 2.0.0, Python 3.11, jax CPU jaxlib, host `ubuntu-super`
(48 cores, 125 GiB RAM). FT-JMP transcripts are rebuilt through
`audit/loans_transcript.py` under the upstream tens_daderp/loans data.

---

## 1. Forty-eight runs: four-method resource benchmark

### 1.1 Definition of one run

One run = one solver applied to one generated problem
`(structure, n_attr)`. The benchmark sweeps:

| Axis | Values | Count |
|---|---|---|
| Method | FTJMP, CLARABEL, OSQP, DYKSTRA | 4 |
| Graph structure | chain, star, cyclic, disconnected | 4 |
| Number of attributes | 4, 6, 8 | 3 |

`4 × 4 × 3 = 48` runs. Source: `audit/results/method_comparison.csv`
(48 rows, no missing or duplicated combination).

### 1.2 Problem generation

`benchmark_core.make_problem(structure, n_attr)`:

- domain size 3 per attribute; RNG seed 11; noise `N(0, 0.18·T)`; total
  `T = 100`; workload is the set of two-way edges induced by the structure.
- The latent joint is drawn from a Dirichlet over the full attribute space,
  marginalized to each edge, then perturbed by Gaussian noise.

### 1.3 Solvers and stopping rules

- **FTJMP**: matrix-free dual APG, tolerance `TOL = 1e-8`.
- **CLARABEL**: interior point, explicit sparse matrix, gap/feas tolerance
  `1e-10`.
- **OSQP**: operator splitting, explicit sparse matrix, `eps_abs = eps_rel =
  1e-10`, `max_iter = 200000`.
- **DYKSTRA**: matrix-free plain dual fixed point, no momentum, no restart;
  primal-movement rule `rel = 1e-7`, checked every 50 iterations,
  `max_iter = 50000`.

### 1.4 Acceptance criterion

`benchmark_worker.py` performs an **independent primal feasibility check** on
the returned candidate (it does not call the solver loop and does not run the
KKT certificate). A run is recorded `converged` when both

- maximum equality residual `< TOL = 1e-8`, and
- maximum non-negativity violation `< TOL = 1e-8`,

otherwise `cap_reached`. This benchmark does **not** run the KKT verifier, so
reaching the solver stopping rule is not equivalent to passing the certificate.

### 1.5 Result

All 48 rows are `converged`. Iteration counts by method and structure:

| Method | chain | star | cyclic | disconnected |
|---|---|---|---|---|
| FTJMP | 100 | 100 | 100 | 100 |
| CLARABEL | 8–9 | 7–9 | 9 | 9–10 |
| OSQP | 100–125 | 75 | 100 | 75–100 |
| DYKSTRA | 100 | 100 | 100–150 | 100 |

Solver wall times are close on these small instances; peak memory is about
163–165 MiB per run (interpreter baseline included). Per-row residuals,
times, and memory are in `method_comparison.csv`.

---

## 2. Fifty-four outputs: Approx-PGM acceptance

### 2.1 Definition of one output

One output = the marginal collection returned by `ApproxMirrorDescent` for one
`(epsilon, seed)` transcript at one outer iteration count. The sweep is:

| Axis | Values | Count |
|---|---|---|
| Epsilon | 0.1, 1.0, 4.0 | 3 |
| Seed | 1001, 1002 | 2 |
| Outer iterations | 10, 30, 100, 300, 600, 1000, 1500, 2000, 3000 | 9 |

`3 × 2 × 9 = 54` outputs. Source:
`audit/baselines/results/acceptance_K64_54.csv` (54 rows).

### 2.2 Input and solver

- Input: the identical FT-JMP IVW marginal tables reconstructed from
  `run_loans_transcript` (Loans, `K = 64`); the noisy total `T` is passed as
  `known_total`.
- Solver: mbi 2.0.0 `ApproxMirrorDescent` (convex generalized belief
  propagation oracle, `oracle_iters = 1`). This is the finite-round
  mirror-descent approximation to the same normalized problem; it carries no
  projection guarantee.
- Fixed step size `2/(L·T)`, where `L` is the Lipschitz constant reported by
  the mbi loss constructor. A unit fixed step is too large at this total and
  stalls the iteration; the theory step is used instead.

### 2.3 Acceptance criterion

For every pair of tables sharing a one- or two-way sub-marginal `J`, project
both tables onto `J`, take the normalized L1 difference divided by the record
count `n`, and keep the maximum over all pairs. An output **passes** only when

```
max_{pairs} || m1_J - m2_J ||_1 / n  <=  1e-7
```

This is the same overlap-consistency residual used by the FT-JMP certificate.

### 2.4 Result

`54 / 54` outputs fail the criterion. Measured maximum overlap discrepancy:

- across all 54 outputs: min `0.8182`, median `1.0933`, max `1.1519`;
- worst case: `epsilon = 0.1`, seed 1002, 3000 iterations, max overlap
  `1.1519`, total deviation `2.76e-9`;
- best case: `epsilon = 1.0`, seed 1002, 10 iterations, max overlap
  `0.8182`;
- maximum total deviation over all outputs: `4.64e-9`; several high-iteration
  outputs contain a zero cell.

Overlap by iteration count (six outputs each):

| iters | min overlap | max overlap |
|---|---|---|
| 10 | 0.8182 | 0.8732 |
| 30 | 0.8655 | 0.9523 |
| 100 | 1.0332 | 1.0932 |
| 300 | 1.0804 | 1.1433 |
| 600 | 1.0900 | 1.1501 |
| 1000 | 1.0929 | 1.1513 |
| 1500 | 1.0935 | 1.1517 |
| 2000 | 1.0936 | 1.1518 |
| 3000 | 1.0934 | 1.1519 |

The residual rises over the first few hundred iterations and then saturates;
it never approaches `1e-7`. The epsilon `0.1` transcripts saturate near
`1.15`, epsilon `1.0` and `4.0` near `1.09`.

### 2.5 Scale feasibility note

The 1024-table and 512-table Loans workloads did not complete one optimizer
round in this mbi 2.0.0 CPU environment (the convex GBP oracle rebuilds the
region graph in pure Python on every call and the inner message loop is a
Python-level pairwise loop; peak memory was about 5 GiB, so this is a compute
bottleneck, not an OOM). The 54-output acceptance table is therefore measured
at `K = 64`, the largest scale that completed on this environment.

---

## 3. Differences from the earlier manuscript wording (not reproduced)

The earlier draft reported 54 outputs, outer rounds from 10,000 to 30,000,
and a maximum overlap discrepancy `3.13e-3` on the full Loans (`K = 1024`).
No surviving script, result file, or Git record reproduces those numbers; the
earlier AIM/PGM scripts depend on modules and data paths that are no longer
present. The figures in Section 2 above are an independent rerun at `K = 64`
with iteration counts 10–3000 and a measured worst-case overlap `1.1519`.
These two sets must not be merged or quoted as if from the same protocol.

The separate `3.13%` in the utility comparison (Loans-1024, epsilon 0.1,
mean L1 reversal) is an unrelated paired-utility figure and is not the overlap
residual discussed here.

## 4. Reproduction artifacts

- `audit/baselines/export_transcripts.py`: rebuild IVW transcripts to
  `transcripts/`.
- `audit/baselines/run_approx_pgm.py`: one estimator run, writes one CSV row
  per iteration count; step size and oracle iterations are CLI flags.
- `audit/baselines/drive_54.sh`: sweep the six transcripts and nine
  iteration counts into `acceptance_K64_54.csv`.
- `audit/results/method_comparison.csv`: the 48-row four-method benchmark.
- Environment: `/mnt/sdd1/datasets_qsong/envs/mbi/bin/python`; transcript
  export requires `AIM_DADERP_PATH` and `FTJMP_LOANS_DATA_DIR`.
