# PREREG — shared-cell ablation 3: confounding with equal exploratory packets, locked 2026-12-22 before running. Results UNREVIEWED.
PI approval: chat 2026-12-22 20:59 ("saya pilih 1"), after ablation 2 could not separate confounding from the number of explored packets.
Code: cell_ablation3.py (execs the unchanged cell.py up to its evaluation). New seeds 51-55. Dev smoke: seed 994, log sizes /100.
Objective fixed: own bits - lambda * slots. Arms: ckd; eps02_big (OLLA + 2% exploration, 14,350,000 packets, about 287,000 explored);
eps02_explore (only the explored packets of the same logs, unconfounded); eps20_log (OLLA + 20% exploration, 1,500,000 packets, about 287,000 explored).
Paired unit: cell (40 per seed) -> 200 paired cells; bootstrap 4000 over cells, seed 20261224.
C1 (adding confounded packets hurts, same logs): eps02_explore - eps02_big cell gain, 95% CI low > 0.
C2 (equal exploration, more confounded packets hurts): eps20_log - eps02_big, 95% CI low > 0.
Descriptive: ckd vs each arm, harmed users, partial correlations (including within explored packets, expected near 0), teacher error vs paired teacher.
Consequences fixed now: C1 and C2 met -> the paper may state that in the cell, confounded OLLA-chosen packets degrade a statistical teacher even when
the same unconfounded exploration is available, and that interventions avoid this. Only one met -> report which, no general claim.
Neither met -> no claim that confounding degrades the cell teacher; the earlier failures are attributed to too little exploration. All outcomes reported.
Limits stated in advance: one simulator, one confounding mechanism (OLLA offset), synthetic channel.
