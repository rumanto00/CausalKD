#!/bin/bash
# Order: edge (3) + logs (12) training together, then evaluations, then hidden (24, in two batches), then K2.
N="$(cd "$(dirname "$0")" && pwd)"; cd $N; sha256sum -c PREREG_CESNET_FIX.sha256 || exit 1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1; PY=$HOME/venvs/nexora-ckd-cu128/bin/python
cd $N/edge; for s in 14 15 16; do $PY edge_ckd.py $s nets/s$s > nets/s$s.log 2>&1 & done
cd $N/logs; for s in 17 18 19; do
 $PY log_ckd2.py $s nets/s${s}_a int int_opt:.1 > nets/s${s}_a.log 2>&1 &
 $PY log_ckd2.py $s nets/s${s}_b int_pes:.1 q_rule:100 > nets/s${s}_b.log 2>&1 &
 $PY log_ckd2.py $s nets/s${s}_c wm_rule:1 wm_rule > nets/s${s}_c.log 2>&1 &
 $PY log_ckd2.py $s nets/s${s}_d wm_noisy:1 > nets/s${s}_d.log 2>&1 &
done; wait
cd $N/edge; $PY eval_ckd.py test 5679 test/eval.json nets/s14.pt nets/s15.pt nets/s16.pt > test/eval.txt 2>&1 && $PY ci.py test/eval.json > test/ci.txt 2>&1 &
cd $N/logs; for k in a b c d; do $PY ../edge/eval_ckd.py test 9112 test/eval_$k.json nets/s17_$k.pt nets/s18_$k.pt nets/s19_$k.pt > test/eval_$k.txt 2>&1 & done; wait
$PY ci_logs.py test/eval_a.json test/eval_b.json test/eval_c.json test/eval_d.json > test/ci.txt 2>&1
for g in 1 3; do for s in 17 18 19; do for a in int wm_rule:1 wm_obs:1 q_rule:100; do o=g${g}_s${s}_${a%%:*}; $PY hid_ckd.py $s htest/$o $g $a > htest/$o.log 2>&1 & done; done; wait; done
for g in 1 3; do $PY hid_ckd.py 0 $N/logs/htest/eval_g$g.json $g eval 9112 test $N/logs/htest/g${g}_s*_*.pt > htest/eval_g$g.txt 2>&1 & done; wait
A=""; for s in 17 18 19; do t=$((s-3)); A="$A ckd@s$s=nets/s${s}_a.pt:kd_int serra@s$s=nets/s${s}_c.pt:kd_wm_rule@1 assoc@s$s=nets/s${s}_b.pt:kd_q_rule@100 own@s$t=../edge/nets/s$t.pt:kd_own"; done
$PY k2_eval.py test 7891 120 k2test/k2.json $A > k2test/k2.txt 2>&1
echo DONE > $N/done
