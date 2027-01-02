# 19-site development run (Section VII-B)

One development seed (996), not preregistered; no test seed was run. `mc_mlb_v2.py` trains and evaluates the policies, `mc_mlb_v2.diff` shows the changes from the earlier version, and the stored results are in `dev/` and the two CSV files.

Setting: 19 three-sector sites (57 cells), load balancing through cell offsets of -3, 0 or +3 dB, label horizon 300 TTI, drop-paired comparison with no load balancing.

| Policy | Change in mean delay (TTI) |
|---|---|
| Classic rule on backlog (`mlb_rule_backlog`) | -17.39 |
| Classic rule (`mlb_rule`) | -10.66 |
| Distilled student, mean and worst-cell backlog (`ckd_tail`) | -4.23 |
| Distilled student, system backlog (`ckd`) | -1.50 |
| Bandit with equal budget (`sys_bandit_eq`) | -0.80 |
| Student with own-cell labels (`kd_own`) | +21.68 |

No learned policy beat the classic backlog rule. This is a single seed and a single load, so it supports no claim beyond that.
