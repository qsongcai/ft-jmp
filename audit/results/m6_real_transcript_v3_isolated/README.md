# M6 isolated real-transcript QP comparison

This directory contains the process-isolated M6 comparison on the same Loans DP transcript for each K.

## Protocol

- Data: one AIM+GReM/IVW Loans transcript per K, epsilon=1.0, seed=1001.
- Methods: FT-JMP matrix-free solver, Star-equality sparse QP, and auxiliary-marginal sparse QP.
- Each method runs in its own Python process so `ru_maxrss` is not the cumulative peak of the other methods.
- FT-JMP uses `rel=1e-9`.
- Explicit QPs solve the dimensionless `p=z/T` problem and recover count-scale residuals and objectives.
- Clarabel is tried at tolerances `1e-10`, `1e-11`, and `1e-12` until the normalized equivalence targets are met.
- If Clarabel does not return a usable optimal solution, SCS is used as a recorded fallback at `eps=1e-10`.
- Normalized targets are feasibility `1e-8`, solution difference `1e-7`, and objective relative difference `1e-8`.

## Timing fields

- `build_s`: layout/model construction time for the selected attempt.
- `solve_s`: selected solver-reported solve time.
- `wall_s`: wall time for the selected solve call, including solver-side compilation where applicable.
- `method_wall_s`: total method wall time, including all tolerance attempts and any fallback.
- `peak_rss_mib`: peak resident set size of that method's isolated process.

The selected solver time and total method wall time must not be conflated. For example, a tighter successful Clarabel attempt can follow failed or insufficiently accurate attempts.

## Files

- `m6_k{K}_..._{method}.json`: selected metrics, KKT/equality residuals, and all solver attempts.
- `m6_k{K}_{method}_attempts.csv`: flat attempt table.
- `m6_isolated_summary.csv`: selected rows for all K and methods.
- `environment.json`: hardware, software, thread, and target metadata.
- `run.log`: orchestration log.

These results are limited to K=64, 128, and 256 on the recorded 4-vCPU cloud host. They do not establish a large-K crossover or a universal memory scaling law.
