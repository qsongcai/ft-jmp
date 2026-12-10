#!/usr/bin/env bash
# Full certificate suite for the revision: 90 new-dataset runs, then the six
# Loans sizes in fresh subprocesses at rel=1e-9.
# The upstream GReM checkout is found through AIM_DADERP_PATH (defaults to a
# sibling directory named tens_daderp). The reconstructed Loans subset is found
# through FTJMP_LOANS_DATA_DIR (defaults to this directory).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${FTJMP_CERT_LOG:-$HERE/results/cert_r3_run.log}"
mkdir -p "$HERE/results"

echo "===== START $(date '+%F %T') =====" >> "$LOG"

echo "----- phase 1: new-dataset 90 certs -----" >> "$LOG"
( cd "$HERE" && python3 cert_newds_all.py ) >> "$LOG" 2>&1

echo "----- phase 2: loans six-size certs (rel=1e-9) -----" >> "$LOG"
for K in 64 128 256 512 768 1024; do
  echo ">>> K=$K start $(date '+%F %T')" >> "$LOG"
  ( cd "$HERE" && python3 cert_loans_worker.py "$K" 1.0 1001 1e-9 ) >> "$LOG" 2>&1
  echo ">>> K=$K done $(date '+%F %T')" >> "$LOG"
done

echo "===== ALL DONE $(date '+%F %T') =====" >> "$LOG"
