#!/bin/bash
cd "$(dirname "$0")"; sha256sum -c PREREG_ABLATION2.sha256 || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=; mkdir -p test_ablation2
PY=$HOME/venvs/nexora-ckd-cu128/bin/python
for s in 46 47 48 49 50; do $PY cell_ablation2.py $s test_ablation2/s$s.json > test_ablation2/s$s.txt 2>&1 & done; wait
$PY ci_ablation2.py > test_ablation2/ci.txt 2>&1; echo DONE > test_ablation2/done
