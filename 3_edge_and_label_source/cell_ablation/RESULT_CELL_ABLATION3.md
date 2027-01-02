# RESULT — shared-cell ablation 3 (confounding with equal exploration). PREREG_CELL_ABLATION3.md, locked 2026-12-22 21:02:16. UNREVIEWED.
Source: test_ablation3/ci.txt (seeds 51-55, 200 paired cells, bootstrap 4000, seed 20261224).
C1 MET: eps02_explore - eps02_big +0.1423 [+0.1263, +0.1581]. Same logs; adding about 14 million confounded OLLA-chosen packets to the
   ~287,000 randomly explored packets turned a positive cell gain (+0.034 to +0.056) into a loss (-0.195 to -0.004) and raised harmed users
   from 0-6 to 120-155 of 160.
C2 MET: eps20_log - eps02_big +0.1703 [+0.1561, +0.1845] (about 300,000 vs 287,000 explored packets; confounded share 80% vs 98%).
Confounding check: partial correlation of logged MCS and hidden SINR given the report 0.146-0.148 (eps02 logs), 0.059-0.063 (eps20 logs),
   and -0.002 to +0.002 within the explored packets only.
Descriptive: ckd - eps02_big +0.1542 [+0.1410, +0.1681]; ckd - eps02_explore +0.0119 [+0.0070, +0.0170];
   ckd - eps20_log -0.0160 [-0.0211, -0.0112] (eps20_log gave higher throughput than ckd on these seeds; harmed 22-49 vs ckd 31-82).
   Teacher MAE vs paired: eps02_big 0.27-0.35, eps02_explore 0.19-0.25, eps20_log 0.18-0.23.
Reading fixed by the prereg: in the cell, confounded OLLA-chosen packets degrade a statistical teacher even when the same unconfounded
exploration is available, and paired interventions avoid this. Not shown: that interventions beat logs with enough random exploration
(eps20_log beat ckd here; ablation 1 gave the same sign, ablation 2 the opposite).
