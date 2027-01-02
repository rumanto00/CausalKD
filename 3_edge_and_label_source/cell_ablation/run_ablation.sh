#!/bin/bash
cd "$(dirname "$0")"; sha256sum -c PREREG_ABLATION.sha256 || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=; mkdir -p test_ablation
PY=$HOME/venvs/nexora-ckd-cu128/bin/python
for s in 41 42 43 44 45; do $PY cell_ablation.py $s test_ablation/s$s.json > test_ablation/s$s.txt 2>&1 & done; wait
$PY ci_ablation.py > test_ablation/ci.txt 2>&1; echo DONE > test_ablation/done
