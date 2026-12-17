#!/bin/bash
# Resume selected Dykstra benchmarks without rerunning completed methods.
# Usage:
#   KS="512 768 1024" METHODS="fixed" bash audit/run_dykstra_selected.sh
set -u

KS=${KS:-"512 768 1024"}
METHODS=${METHODS:-"fixed"}

export AIM_DADERP_PATH=$HOME/ft-jmp-work/tens_daderp
export FTJMP_LOANS_DATA_DIR=$HOME/ft-jmp-work/loans
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$HOME/ft-jmp-work/ft-jmp" || exit 1
mkdir -p audit/results/dykstra_logs

run_one() {
  K=$1
  M=$2
  LOG="audit/results/dykstra_logs/K${K}_${M}_rerun.log"
  {
    echo "RERUN START K=$K method=$M $(date)"
    python3 audit/dykstra_time_to_accuracy.py "$K" "$M"
    echo "RERUN DONE  K=$K method=$M $(date)"
  } >> "$LOG" 2>&1
}

echo "SELECTED START $(date) KS=[$KS] METHODS=[$METHODS]"
for K in $KS; do
  for M in $METHODS; do
    run_one "$K" "$M" &
  done
done
wait
echo "SELECTED ALL DONE $(date)"
