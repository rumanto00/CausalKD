# PREREG — Milan MEC with corrected (uncapped) queue cost, locked 2026-12-19 before running. Results UNREVIEWED.
PI approval: chat 2026-12-19 20:07 ("baik di t3 saja"), after the R4 finding of RESULT_MEC_OPS.md (capped cost hides long queues).
Code: mec_fix.py = mec_ops.py with one change applied to the simulator step before any training: per-site cost c = 0.5 q without the cap at 1,
for kept and forwarded load. Everything else (data, rings, day split, students, rule search, metrics) unchanged. New seeds 31-35. MU 0 and 10.
Analysis: ci_mec_fix.py = ci_mec_ops.py reading test_fix/ (same bootstrap, same thresholds), plus R5.
R1: CausalKD - own-effect utility, CI low > 0 at loads 1.6 and 1.7.
R2: CausalKD - direct student, CI low > 0 at all loads.
R3: constrained CausalKD harms fewer sites (drop > 0.002) than own-effect in every seed and load.
R5: CausalKD mean backlog <= 1.10 x own-effect mean backlog at loads 1.6 and 1.7 (no queue blow-up).
Consequences: R1 and R5 met -> the paper reports the corrected model as the main Milan result and the capped model, with its flaw, as a sensitivity result.
Otherwise the Milan claim is narrowed to what is met (e.g., harm reduction by the constraint) and both models are reported. All outcomes reported.
