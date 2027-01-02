#!/bin/bash
cd "$(dirname "$0")"; sha256sum -c PREREG_ABLATION3.sha256 || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=; mkdir -p test_ablation3
PY=$HOME/venvs/nexora-ckd-cu128/bin/python
for s in 51 52 53 54 55; do $PY cell_ablation3.py $s test_ablation3/s$s.json > test_ablation3/s$s.txt 2>&1 & done; wait
$PY ci_ablation3.py > test_ablation3/ci.txt 2>&1; echo DONE > test_ablation3/done
