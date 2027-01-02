# RECORD - CESNET congestion-weighted distillation, seeds 14-16 (2026-12-24)
Status: exploratory, not preregistered.
Why: on 23 Dec seed 16 stopped with KeyError 16 in the anchor check before its JSON was written (causalkd_congestion_loss_cesnet_20261223).
Code change against the original run_ablation.py: HERE path, and seed-16 anchor values copied from stage/test/eval.txt.
Checks (compare.py, logs/compare.log): seeds 14-15 equal the 23 Dec JSONs exactly (max node difference 0); all 30 seed-16 result lines equal the
23 Dec log; anchor check max difference 0.0000 for all seeds; unit tests 0 failures.
Load 3.5, utility vs rule (s14/s15/s16): control +0.0126/-0.1679/+0.0166; cong_full +0.0206/+0.0206/+0.0207, mean +0.0207 [+0.0138, +0.0291].
cong_full - control +0.0669 [+0.0101, +0.1442]; cong_full - own-site student +0.0113 [+0.0057, +0.0183] (ring bootstrap, trained models fixed).
Limits: a repeat with the same seeds shows reproducibility, not new evidence; three seeds; same test rings that revealed the failure; weights untuned.
