# RESULT — shared-cell ablation of the label source (objective fixed). PREREG_CELL_ABLATION.md (sha 49aef8a2), locked 2026-12-22 19:27:47. UNREVIEWED.
Source: test_ablation/ci.txt (seeds 41-45, 200 paired cells, bootstrap 4000, seed 20261222).
A1 MET: partial correlation of logged MCS with hidden SINR given the report: eps_log 0.076-0.078, olla_log 0.212-0.219, rand_log |r| <= 0.001.
A2 NOT MET: rand_log - eps_log -0.0151 [-0.0202, -0.0102]; ckd - eps_log -0.0065 [-0.0109, -0.0023]. The confounded log with 20% exploration
   gave the HIGHEST cell throughput (per seed 0.080/0.063/0.058/0.049/0.070 vs ckd 0.069/0.071/0.042/0.060/0.046), but harmed more other
   users (21-78 of 160 vs ckd 39-51, rand_log 0-19).
A3 MET: ckd - rand_log +0.0086 [+0.0040, +0.0131] (paired interventions beat randomized single-action logs at equal outcome count).
Descriptive (prereg: cannot isolate confounding, mixes it with coverage): olla_log collapsed, cell -2.60 to -3.31, harmed 157-160 of 160;
   ckd - olla_log +2.965 [+2.831, +3.103]; its teacher's scores were far from the paired teacher (MAE 1.76-1.89 vs 0.19-0.25 for the
   other logs; argmax agreement 0.3-37.5%). All 25 MCS appeared in OLLA logs, top-5 MCS share 42-45%.
Reading fixed by the prereg: A2 not met -> no claim that confounding limits log-trained teachers in the cell; with exploration, a teacher
fitted on confounded logs matched or beat the interventional teacher on throughput. The collapse on pure OLLA logs is consistent with
stronger confounding (0.22) but is not attributed to it.
