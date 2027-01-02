# PREREG — CESNET edge tests repeated with the corrected (uncapped) queue cost, locked 2026-12-19 before running. Results UNREVIEWED.
PI approval: chat 2026-12-19 22:24 ("iya setuju"), after RESULT_MEC_OPS.md showed that the cost cap min(1, 0.5 q) hides long queues.
Code: copies of causalkd_edge_20261217/{edge_ckd,eval_ckd,ci,strong_rule}.py, causalkd_logs_20261217/{log_ckd2,hid_ckd,k2_eval,ci_logs}.py and
c2bc_interference_20261217/cert.py (originals untouched), with ONLY two changes: the cost cap at 1 is removed in every simulator step (kept and
forwarded load), and paths point to this folder. Hyper-parameters chosen on dev under the capped model (uncertainty penalty 1, q weight 100) are kept.
New training seeds and new ring seeds (never used): edge seeds 14-16, evaluation ring seed 5679; logs/hidden seeds 17-19, ring seed 9112
(hidden-load ring seed 9113 inside hid_ckd.py); K2 ring seed 7891. Loads, days, institutions and rules as in the original preregistrations.
Criteria = the original ones, re-tested under the corrected cost:
 E (PREREG_EDGE): CausalKD - rule, CausalKD - own-effect and CausalKD - direct, 95% interval above 0 at loads 2.5, 3.0 and 3.5.
 L1-L3 (PREREG_LOGS): as written there (learned-from-logs model with penalty vs rule; vs association label; non-inferior to interventions with
 the same margins -0.00045 / -0.0013 / -0.0031).
 H1-H3 (PREREG_HIDDEN): as written there.
 K2a/K2b (PREREG_K2): as written there, with nets from seeds 17-19 and own-effect nets from edge seeds 14-16.
Also reported (descriptive): mean queue backlog of each arm where the evaluation code exposes it; otherwise not reported.
Consequences: the paper's CESNET sentences and Table (log comparison) are replaced by the corrected results whatever they show; the capped
results are mentioned once as superseded, with the reason. All outcomes reported.
