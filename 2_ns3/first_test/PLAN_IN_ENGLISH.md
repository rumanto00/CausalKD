# First ns-3 test: the locked plan in English

`KRITERIA_UJI_AKHIR.md` is the plan as it was locked on 26 December 2026 (checksum in `LOCK`). It is written in Indonesian and is left unchanged. This file summarizes it.

**Setting.** 32 users at 30 km/h; users with an even number run the tested method, the others OLLA with a 10% target. Three environments: 3GPP UMi without line of sight, San Francisco, Florence. 17 new seeds each. The reference (0%) is a cell in which all users run OLLA with a 10% target. A seed, not a user, is the unit of replication.

**Choices made before the lock**, on development seeds 1 to 6 in UMi and Munich: slot price 1.4; best OLLA target 15% in UMi and 7% in cities. By a rule written in advance (`../development/ATURAN_HARGA_SLOT.md`), a price of 1.4, 1.8, 2.2 or 2.6 had to beat the best BLER target in cell throughput without a loss in the geometric mean or for the OLLA users. None did, so 1.4 was kept and the result is reported as a trade-off. Price 1.8 is descriptive only.

**Hypotheses** (paired t test, 95% interval; H1 to H4 in this order, H5 separately). All concern total cell throughput; none concerns fairness.

| | Question | UMi | Each city |
|---|---|---|---|
| H1 | Better than the best OLLA target | lower limit above 0 | lower limit above 0 |
| H2 | Against the best BLER rule | above 0 against 20% | not worse than 0.5 points against 10% |
| H3 | Intervention labels against the log, limited to logged MCS values | above 0 | above 0 |
| H4 | Slot price against own throughput | above 0 | above 0 |
| H5 | Equal to a student without a teacher | 90% interval within 1 point | same |

**Rules.** All results are reported, whatever they are. The 5th percentile, the geometric mean and the effect on the OLLA users are always shown next to cell throughput. A seed whose trace cannot be made is replaced by the next number before any controller runs. An error found after the lock is announced, all affected runs are repeated for all methods, and the old runs are kept.

A three-cell test described in the plan was not run.
