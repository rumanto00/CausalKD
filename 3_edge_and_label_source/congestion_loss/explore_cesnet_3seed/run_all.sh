#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd); PY=/home/rumanto/venvs/nexora-ckd-cu128/bin/python; cd "$HERE" || exit 1
E=0; "$PY" unit_test_congestion_loss.py > logs/unit_test.log 2>&1 || E=1
for s in 14 15 16; do "$PY" run_ablation.py --seed $s > logs/s$s.log 2>&1 & P[$s]=$!; done
for s in 14 15 16; do wait ${P[$s]}; c=$?; echo "seed$s exit=$c"; [ $c -eq 0 ] || E=1; done
[ $E -eq 0 ] && "$PY" aggregate_cesnet.py > logs/aggregate.log 2>&1 || E=1
exit $E
