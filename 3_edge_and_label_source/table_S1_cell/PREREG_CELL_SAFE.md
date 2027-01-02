# Per-user constraint in the shared cell: locked test (18 Dec 2026, before seeds 11-13 with the constrained arm)
Code cell.py (sha in PREREG_CELL_SAFE.sha256): ckd_safe1 = CausalKD whose teacher also pays lambda for each slot beyond what OLLA would use on the same packet. Seeds 11-13, nominal (6-26 dB) and shifted (2-30 dB), as PREREG_CELL.md.
Dev (seeds 1-3, nominal): ckd_safe1 cell +0.033/+0.034/+0.007, other users harmed 0/0/1 of 160, own student users -0.001/-0.002/-0.012; ckd_safe3 too conservative (cell -0.03 to -0.11). Weight 1 chosen on dev.
Criteria (nominal): T1 ckd_safe1 harms at most 5 of 160 other users in every seed. T2 ckd_safe1 cell change > 0 (95% bootstrap over the 40 cells, seeds pooled). T3 ckd_safe1 - kd_eff cell > 0.
Report: shifted condition, own-user cost of the constraint, ckd (unconstrained) beside it. A training constraint, not a guarantee.
