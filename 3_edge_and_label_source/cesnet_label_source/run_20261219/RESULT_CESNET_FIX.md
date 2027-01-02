# RESULT — CESNET tests under the corrected (uncapped) queue cost. PREREG_CESNET_FIX.md (sha 8474a3b3). UNREVIEWED.
Scored on 2026-12-20 against the criteria text of the original preregistrations (causalkd_logs_20261217/PREREG_*.md, PREREG_EDGE).
Sources: edge/test/ci.txt, logs/test/ci.txt, logs/htest/eval_g1.txt, logs/htest/eval_g3.txt, logs/k2test/k2.txt.

E  NOT MET. CKD-rule: 2.5 -0.0041 [-0.0104, +0.0008]; 3.0 -0.0253 [-0.0603, +0.0012]; 3.5 -0.1298 [-0.2970, -0.0053].
   CKD-own: -0.0054 [-0.0120, -0.0003]; -0.0296 [-0.0660, -0.0022]; -0.1392 [-0.3073, -0.0135]  (CausalKD WORSE than own-effect).
   CKD-direct: +0.0121 [+0.0033, +0.0241]; +0.0300 [+0.0063, +0.0655]; +0.0754 [+0.0131, +0.1782] (met).
   Seeds disagree strongly (CKD-own per seed at 3.5: -0.032, -0.162, -0.224). Load 2.0 (not preregistered): CKD-own +0.0002 [+0.0002, +0.0003].
L1 NOT MET (wm_rule@1 - rule: -0.0021 [-0.0059, +0.0008]; -0.0056 [-0.0154, +0.0019]; -0.0456 [-0.0871, -0.0118]).
L2 NOT MET (wm_rule@1 - q_rule@100: 2.5 and 3.0 intervals include 0; 3.5 -0.0430 [-0.0834, -0.0101]).
L3 MET (wm_rule@1 - int lower ends +0.0111 / +0.0526 / +0.2355 above the margins); the log-learned model is far better than the
   intervention student here because the intervention student collapses (int - rule: -0.0316, -0.1487, -1.0634).
L4 NOT MET (int_pes@.1 beats wm_rule@1 at 3.0 and 3.5).
L5 NOT MET (int - q_rule@100 negative at all three loads).
H1 NOT MET (mild omission: wm_rule@1 - rule -0.0113, -0.0359, -0.1844, intervals below 0).
H2 MET (strong omission: int - wm_rule@1 +23.2 [10.3, 38.9] at 3.0, +58.5 [26.0, 100.0] at 3.5; the log model diverges, utilities of order -10 to -100).
H3 MET (int - rule intervals include 0 at 3.0 and 3.5).
K2a NOT MET (ckd - assoc above 0 in 2 of 9 cells: neighbors greedy at 2.5 and 3.0).
K2b NOT MET (ckd - serra above 0 in 3 of 9 cells; dev had predicted failure).

Pattern: with the queue cost unbounded, learned edge policies on CESNET at loads 2.5-3.5 are unstable across seeds, with very large losses
at single nodes (worst node down to -373 for int at 3.5; -4817 for the log model without penalty). The rule or the own-effect student is
usually best. Only H2/H3 (interventions vs a log model that misses a strong cause) survive, and H2 is driven by the log model diverging.
Consequence fixed in the prereg: the capped CESNET results in the paper are replaced by these results and noted once as superseded.
Not done (would be a post-hoc change): retuning loads, penalty or q weight for the uncapped cost; any such run needs a new prereg.
