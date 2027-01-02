# RESULT — CausalKD congestion-weighted distillation, preregistered 10-seed confirmatory run

Run: 2026-12-24, folder `causalkd_congestion_10seed_20261224`, per PREREG.md (locked by LOCK.sha256).
Command: `bash run_all.sh`; started once; no reruns needed.

## Verdict (copied exactly from out/analysis.txt)

```
VERDICT {'H1': 'MET', 'H2': 'MET', 'H3': 'MET', 'H4': 'MET'}
OUTCOME confirmed
```

## Set A and set B lines at load 3.5 (copied exactly from out/analysis.txt)

```
load 3.5: cw-ord +0.0274 [+0.0024, +0.0877] | cw-rule +0.0183 [+0.0015, +0.0270] | cw above rule 9/10 | harmed cw-ord -23.8000 [-31.2000, -16.9000] | cw-own +0.0094 [-0.0060, +0.0324]
```
(SET A, primary, dev institutions)

```
load 3.5: cw-ord +0.1111 [+0.0149, +0.2581] | cw-rule +0.0173 [+0.0126, +0.0234] | cw above rule 10/10 | harmed cw-ord -24.9000 [-35.9000, -15.9000] | cw-own +0.0712 [+0.0047, +0.2514]
```
(SET B, secondary, paper's test institutions)

## Ordinary students below the rule (from out/analysis.txt, `seeds below rule: 'ord'`)

| Set | Load | ord below rule (of 10) | exact 95% binomial interval |
|---|---|---|---|
| A | 3.5 | 6 | [0.262, 0.878] |
| A | 3.0 | 0 | [0.0, 0.308] |
| A | 2.5 | 0 | [0.0, 0.308] |
| B | 3.5 | 8 | [0.444, 0.975] |
| B | 3.0 | 6 | [0.262, 0.878] |
| B | 2.5 | 9 | [0.555, 0.997] |

Ordinary distillation fails often on set A at load 3.5, so the "rarely fails / inconclusive" branch of PREREG does not apply.

## Crashes and deviations

- None. Lock hash check passed; reproduction gate seed 14 passed ("REPRODUCED", anchor check max diff 0.0000, PASS); all 10 teachers trained; all 20 student evaluations (10 seeds x sets A and B) produced results including every seed; analysis ran with empty stderr; run_all.sh exited 0 with "ALL DONE".
- No file was edited: PREREG.md, LOCK.sha256, all .py and .sh files, seeds, weights and criteria untouched.

## Notes

- Set A load 3.0, H1 contrast: cw-ord +0.0009 [-0.0000, +0.0033] — interval touches zero; lower bound rounds to -0.0000 as printed.
- On set A load 3.5, one congestion-weighted seed (third in the per-seed list, -0.00308) is below the rule, i.e. 9/10, which meets H3's "at least 9 of 10" exactly.
- H4 intervals are negative on both sets at all three loads (congestion-weighted harms fewer sites than ordinary distillation).
- Per PREREG outcome table, "H1 and H2 met" → "The loss becomes a confirmed contribution".
