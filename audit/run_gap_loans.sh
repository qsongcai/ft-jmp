#!/bin/bash
set -e
: "${FTJMP_LOANS_DATA_DIR:?set FTJMP_LOANS_DATA_DIR to the Loans data directory}"
: "${AIM_DADERP_PATH:?set AIM_DADERP_PATH to the GReM source directory}"
for K in 128 256 512 768 1024; do
  echo "=== K=$K $(date)"
  python3 audit/gap_loans_worker.py $K
done
echo "ALL DONE $(date)"
