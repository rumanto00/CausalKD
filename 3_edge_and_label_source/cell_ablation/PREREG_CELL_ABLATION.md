# PREREG — shared-cell ablation of the label source (objective fixed), locked 2026-12-22 before running. Results UNREVIEWED.
PI approval: chat 2026-12-22 19:24 ("ya ablation dulu"), after co-promotor Ruki Harwahyu asked whether the gain comes from the
causal (interventional) supervision or only from the network-wide objective.
Code: cell_ablation.py (execs the unchanged cell.py up to its evaluation). New seeds 41-45 (never used). Dev smoke: seed 996, budgets /100.
Objective fixed for every arm: own bits - lambda * slots used. Arms: ckd (paired interventions, as in the paper); rand_log (cell logs, uniformly
random MCS: randomized, unconfounded); olla_log (all-OLLA cell logs: confounded and with little MCS coverage); eps_log (OLLA logs with 20%
uniform exploration: confounded, full coverage). Each log arm 1,500,000 packets; same teacher and student networks and fitting budgets.
Paired unit: cell (40 per seed) -> 200 paired cells; bootstrap 4000 over cells, seed 20261222.
A1 (confounding exists): partial correlation of logged MCS and hidden SINR given the report > 0.05 in eps_log in all seeds, and |.| < 0.02 in rand_log.
A2 (confounding hurts the statistical teacher): rand_log - eps_log AND ckd - eps_log cell gain, 95% CI low > 0.
A3 (interventions match randomized logs at equal outcomes): ckd - rand_log CI low > -0.10 * |mean ckd cell gain|.
olla_log is reported descriptively (it mixes confounding with missing MCS coverage, so it cannot isolate confounding).
Consequences fixed now: A2 met -> the paper may state that, with the same objective, labels from confounded operational logs lose
cell throughput that randomized or interventional labels keep. A2 not met -> no claim that confounding limits log-trained teachers in the cell;
the cell gain is then attributed to the objective. A3 not met -> no claim that paired interventions match randomized logs. All outcomes reported.
Limits stated in advance: one simulator, one confounding mechanism (OLLA offset), synthetic channel model.
