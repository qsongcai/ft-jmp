#!/bin/bash
set -e
export FTJMP_LOANS_DATA_DIR=/home/user/Doubao/chats/38450766246766082/exp_ftjmp
export AIM_DADERP_PATH=/home/user/Doubao/chats/38450766246766082/tens_daderp
for K in 128 256 512 768 1024; do
  echo "=== K=$K $(date)"
  python3 audit/gap_loans_worker.py $K
done
echo "ALL DONE $(date)"
