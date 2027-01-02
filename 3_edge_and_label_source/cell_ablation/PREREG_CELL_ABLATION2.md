# PREREG — shared-cell ablation 2: confounding vs action coverage, locked 2026-12-22 before running. Results UNREVIEWED.
PI approval: chat 2026-12-22 20:10 ("jalankan"), after ablation 1 (RESULT_CELL_ABLATION.md) showed confounding exists (A1) but could not
separate it from missing coverage in pure OLLA logs.
Code: cell_ablation2.py (execs the unchanged cell.py up to its evaluation). New seeds 46-50 (never used). Dev smoke: seed 995, budgets /100.
Objective fixed: own bits - lambda * slots. Arms: ckd; eps02_log (OLLA + 2% exploration: full coverage, strong confounding); eps02_ipw (same logs,
inverse-propensity weights from the known logging rule, self-normalized, unclipped); eps20_log and eps20_ipw (20% exploration).
Paired unit: cell (40 per seed) -> 200 paired cells; bootstrap 4000 over cells, seed 20261223.
B1 (strong confounding with full coverage hurts): partial correlation of logged MCS and hidden SINR given the report > 0.15 in eps02 in all seeds,
    AND ckd - eps02_log cell gain 95% CI low > 0.
B2 (correcting the confounding restores the log teacher): eps02_ipw - eps02_log CI low > 0.
B3 (descriptive): eps20_ipw - eps20_log, ckd - eps02_ipw, ckd - eps20_ipw, harmed users, teacher error against the paired teacher, IPW effective sample size.
Consequences fixed now: B1 and B2 met -> the paper may state that in the cell, confounded operational logs, not missing coverage, degrade the
statistical teacher, and that interventions or a known-propensity correction avoid it. B1 met, B2 not met -> confounding hurts but this
correction does not recover it (report weight variance). B1 not met -> no claim that confounding degrades the cell teacher when every action
is tried. All outcomes reported.
Limits stated in advance: one simulator, one confounding mechanism, known logging propensities (rarely known in practice).
