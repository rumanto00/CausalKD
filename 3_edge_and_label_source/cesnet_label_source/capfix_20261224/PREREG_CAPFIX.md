# PREREG - log-model arms of the CESNET label-source tests, rerun after a bug fix. Written 2026-12-24 before running. UNREVIEWED.
PI instruction: chat 2026-12-24 07:41 ("Harusnya di fix dulu").
Bug: PREREG_CESNET_FIX.md removed the cost cap at 1 in the simulator, but the learned log model kept `clamp(0, 1)` on its predicted cost
(hid_ckd.py line 55, log_ckd2.py line 53). Log-model teachers were therefore trained on a capped cost and scored on the uncapped one.
It affects every wm_* arm (log model with/without recorded hidden load, no penalty, noisy logs) and the "serra" arm of K2. It does not touch
the intervention arms or the association label, whose locked networks are reused unchanged.
Change: clamp(0, 1) -> clamp(min=0) in those two lines. Nothing else: same seeds 17-19, data, rings (9112/9113, 7891), loads, steps, penalty 1, student.
Criteria: L1-L4, H1, H2, K2b exactly as in the original preregistrations, re-scored. L5, H3, K2a do not involve the log model and stay as they are.
Check: the reused intervention and association arms must reproduce their 20 Dec numbers exactly.
Added question fixed now (descriptive): with the hidden load recorded, does wm_obs:1 still fall below the rule at 3.0 and 3.5?
Consequences: Fig. 4, Section VI-B, the abstract, the conclusion and Table XII are replaced by these results whatever they show. If interventions
no longer beat the log model under omitted load, that claim is removed. No further tuning of the log model after seeing the result.
Limits known now: same test rings as the buggy run; three seeds; hyperparameters chosen under the old capped cost.
