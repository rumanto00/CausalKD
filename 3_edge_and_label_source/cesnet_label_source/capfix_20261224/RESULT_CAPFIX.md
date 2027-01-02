# RESULT - log-model arms after removing the leftover cost cap (2026-12-24). UNREVIEWED. Run the run.
Check: reused intervention and association arms reproduce the 20 Dec summary numbers exactly.
L1 NOT MET. L2 NOT MET. L3 NOT MET (was MET): lower ends +0.0024, -0.0001, -0.2672; fails at load 3.5. L4 NOT MET.
H1 NOT MET (wm_rule:1 - rule -0.0425 / -0.2342 / -1.7585). H2 MET (int - wm_rule:1 +24.3 [11.1, 39.9] at 3.0, +50.1 [22.8, 83.4] at 3.5).
K2b NOT MET (ckd - serra above 0 in 1 of 9 cells).
Mild omission: int - wm_rule:1 +0.043 / +0.243 / +1.763, all intervals above 0. No hidden load: wm_rule:1 - int +0.0075 / +0.0226 / +0.0266, last two include 0.
Recorded hidden load (wm_obs:1 - rule): mild -0.029 / -0.155 / -1.063; strong -1.06 / -4.29 / -12.86. Better than wm_rule:1 at every load, still below the rule.
Reading: the cap was a real bug but not the main cause of the log model's failure.
EXPLORATORY diagnosis (diag/, designed after seeing results): with hidden load recorded, strong level, the model predicts queues accurately (bias < 0.001) and
matches logged costs, but under its own teacher's actions predicts cost 0.076-0.095 where the simulator gives 0.391-0.691. The logs come from one rule and lack those actions.
Open: would a log model that uses the known cost formula, or logs with random actions, close the gap? Not run; needs approval.
