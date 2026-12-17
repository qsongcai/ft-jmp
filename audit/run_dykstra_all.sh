#!/bin/bash
# Unified time-to-accuracy: K=128..1024, APG then fixed point per K.
# One thread per process; five K drivers in parallel on a 48-core host.
set -u
export AIM_DADERP_PATH=$HOME/ft-jmp-work/tens_daderp
export FTJMP_LOANS_DATA_DIR=$HOME/ft-jmp-work/loans
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd $HOME/ft-jmp-work/ft-jmp
mkdir -p audit/results/dykstra_logs

run_k() {
  K=$1
  for M in apg fixed; do
    echo "START K=$K method=$M $(date)"
    python3 audit/dykstra_time_to_accuracy.py "$K" "$M"
    echo "DONE  K=$K method=$M $(date)"
  done
}

echo "MASTER START $(date)"
for K in 128 256 512 768 1024; do
  run_k "$K" > audit/results/dykstra_logs/K${K}.log 2>&1 &
done
wait
echo "MASTER ALL DONE $(date)"
