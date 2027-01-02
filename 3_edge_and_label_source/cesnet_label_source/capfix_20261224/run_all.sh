#!/bin/bash
O=/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219; N=/home/rumanto/simulator/orchestration/causalkd_cesnet_logmodel_capfix_20261224
cd $N && sha256sum -c PREREG.sha256 || exit 1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1; PY=$HOME/venvs/nexora-ckd-cu128/bin/python; export PY
cd $N/logs
{ for g in 3 1; do for s in 17 18 19; do for a in wm_rule wm_obs; do o=g${g}_s${s}_$a; echo "$PY hid_ckd.py $s htest/$o $g $a:1 > htest/$o.log 2>&1"; done; done; done
  for s in 17 18 19; do echo "$PY log_ckd2.py $s nets/s${s}_c wm_rule:1 wm_rule > nets/s${s}_c.log 2>&1"; echo "$PY log_ckd2.py $s nets/s${s}_d wm_noisy:1 > nets/s${s}_d.log 2>&1"; done; } > jobs.txt
xargs -P 9 -I{} bash -c "{}" < jobs.txt || exit 1
for k in c d; do $PY $O/edge/eval_ckd.py test 9112 $N/logs/test/eval_$k.json $N/logs/nets/s17_$k.pt $N/logs/nets/s18_$k.pt $N/logs/nets/s19_$k.pt > test/eval_$k.txt 2>&1 & done
for g in 1 3; do F=""; for s in 17 18 19; do F="$F $O/logs/htest/g${g}_s${s}_int.pt $O/logs/htest/g${g}_s${s}_q_rule.pt $N/logs/htest/g${g}_s${s}_wm_obs.pt $N/logs/htest/g${g}_s${s}_wm_rule.pt"; done
 $PY hid_ckd.py 0 $N/logs/htest/eval_g$g.json $g eval 9112 test $F > htest/eval_g$g.txt 2>&1 & done
A=""; for s in 17 18 19; do t=$((s-3)); A="$A ckd@s$s=$O/logs/nets/s${s}_a.pt:kd_int serra@s$s=$N/logs/nets/s${s}_c.pt:kd_wm_rule@1 assoc@s$s=$O/logs/nets/s${s}_b.pt:kd_q_rule@100 own@s$t=$O/edge/nets/s$t.pt:kd_own"; done
$PY k2_eval.py test 7891 120 k2test/k2.json $A > k2test/k2.txt 2>&1 &
wait
$PY ci_logs.py $O/logs/test/eval_a.json $O/logs/test/eval_b.json test/eval_c.json test/eval_d.json > test/ci.txt 2>&1 || exit 1
for f in htest/eval_g1.json htest/eval_g3.json k2test/k2.json test/eval_c.json test/eval_d.json; do [ -s $f ] || exit 1; done
echo DONE > $N/done
