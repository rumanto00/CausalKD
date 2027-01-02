#!/bin/bash
# Order: hashes, reproduction gate, teachers (seeds 20-29), students and evaluation on sets A and B, analysis.
cd "$(dirname "$0")" || exit 1; H=$PWD; PY=/home/rumanto/venvs/nexora-ckd-cu128/bin/python; export CUDA_VISIBLE_DEVICES= ; mkdir -p logs out nets
sha256sum -c LOCK.sha256 || exit 1
echo "GATE $(date +%T)"; [ -s out/ablation_test_s14.json ] || $PY run_ablation.py --seed 14 > logs/repro_s14.log 2>&1 || exit 2
$PY check_repro.py | tee logs/check_repro.txt; [ "${PIPESTATUS[0]}" = 0 ] || exit 2
echo "TEACHERS $(date +%T)"; seq 20 29 | xargs -P 6 -I{} bash -c "[ -s nets/s{}.pt ] || $PY stage/edge_ckd.py {} $H/nets/s{} > logs/train_s{}.log 2>&1" || exit 3
echo "STUDENTS $(date +%T)"; for s in $(seq 20 29); do echo "dev 20261225 $s"; echo "test 5679 $s"; done | xargs -P 6 -L1 bash -c '[ -s out/ablation_$1_s$3.json ] || '"$PY"' run_ablation.py --seed $3 --group $1 --ringseed $2 --initseed $((20270000+$3)) > logs/$1_s$3.log 2>&1' _ || exit 4
echo "ANALYSIS $(date +%T)"; $PY analyze.py out > out/analysis.txt 2>logs/analyze.err || exit 5
cat out/analysis.txt; echo "ALL DONE $(date +%T)"
