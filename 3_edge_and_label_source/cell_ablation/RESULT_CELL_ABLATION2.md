# RESULT — shared-cell ablation 2 (confounding vs coverage). PREREG_CELL_ABLATION2.md (sha 2dae10d8), locked 2026-12-22 20:13:21. UNREVIEWED.
Source: test_ablation2/ci.txt (seeds 46-50, 200 paired cells, bootstrap 4000, seed 20261223).
B1 NOT MET as written. Its performance part held: ckd - eps02_log +0.1198 [+0.1089, +0.1305]; eps02_log cell -0.121 to +0.006, harmed
   114-147 of 160 (ckd 28-60). Its confounding threshold failed narrowly: partial correlation in eps02 was 0.140-0.144, below the fixed 0.15.
B2 NOT MET: eps02_ipw - eps02_log -0.0226 [-0.0370, -0.0071]. Inverse-propensity weighting lowered throughput further, but cut harmed users
   from 114-147 to 3-22. Effective sample size was 2.1% of the logs (max weight 1250), so the weighted teacher rests on about 31,000 packets.
Descriptive: eps20_ipw - eps20_log -0.0250 [-0.0322, -0.0176]; ckd - eps20_log +0.0140 [+0.0081, +0.0198] on these seeds, whereas
   ablation 1 (seeds 41-45) gave ckd - eps_log -0.0065 [-0.0109, -0.0023]: the sign differs between the two seed sets.
   ckd - eps02_ipw +0.1424; ckd - eps20_ipw +0.0390. Teacher MAE vs paired: eps02_log 0.24-0.31, eps20_log 0.17-0.22.
Reading fixed by the prereg: B1 not met -> no claim that confounding degrades the cell teacher when every action is tried.
Caveats: eps02 differs from eps20 in both confounding (0.14 vs 0.077) and the number of exploratory packets (about 29,000 vs 287,000), so even
the performance half of B1 does not isolate confounding. The known-propensity correction did not recover throughput at this sample size.
