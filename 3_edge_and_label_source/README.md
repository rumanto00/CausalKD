# Edge sites and label source

    python check.py            # recomputes the stored statistics (NumPy)
    python paper_numbers.py    # recomputes the numbers of the paper
    python paper_numbers.py --selftest   # shows that each of these checks can fail

| Paper | Files |
|---|---|
| Fig. 5, Table S3: label source in the cell | `cell_ablation/test_ablation3` (runs 1 and 2 of Table S1: `test_ablation`, `test_ablation2`) |
| Fig. 6b, Table S4: CESNET | `cesnet/eval.json`, `teacher_gaps.py`, `cesnet_rings.py`; networks `s14.pt` to `s16.pt` |
| Fig. S1, Table S2: Milan | `milan/test_fix` |
| Fig. S2: label source at the edge | `cesnet_label_source/capfix_20261224` (log model), `cesnet_label_source/run_20261219` (all other students) |
| Fig. S3, Table S5, Fig. S5: where the loss arises | `slim`, `replay` |
| Table S6: congestion-weighted loss, three seeds | `congestion_loss/explore_cesnet_3seed`; Milan in `explore_milan_2seed` |
| Fig. 8, Table S7: ten-seed test | `congestion_loss/prereg_cesnet_10seed` (`PREREG.md`, `LOCK.sha256`, `out/analysis.txt`) |
| Table S1, first two rows | `table_S1_cell` |
| Section VI-D: teacher switch in a later week | `PLAN.md`, `LOCK`, `week.npz`, `out14.npz` to `out16.npz`, `runtime.py`, `validate.py`, `score.py`, `result.txt`; `python rerun.py` repeats it |
| Section VII-A: inference time | `inference_c`, `out14.npz` to `out16.npz` |
| Section VII-B: 19-site development run | `multicell_dev` |

`run_20261219` also holds a log model with a capped delay cost; the paper uses the one in `capfix_20261224` (Section S2 of the supplement).

## Repeat from the raw traffic

    bash rebuild.sh milan  /path/to/TelecomItalia-telecommunications-service_provider-10_minutes.h5
    bash rebuild.sh cesnet /path/to/institutions.tar.gz
    bash rebuild.sh replay /path/to/institutions.tar.gz

This takes hours and has not been run from this package. Sources: CESNET-TimeSeries24, https://doi.org/10.5281/zenodo.13382427 (CC BY 4.0). Milan internet activity, Telecom Italia Big Data Challenge, https://doi.org/10.7910/DVN/EGZHFV (ODbL 1.0), taken from https://zenodo.org/records/22721975. `week.npz` is a modified subset of CESNET-TimeSeries24: 65 institutions, days 266 to 279, scaled as in `cesnet/prep.py`.

Plans and result notes were written during the study and use the table numbers of earlier drafts. Files covered by a checksum are unchanged and may hold paths of the original computer. The software versions are in `env.txt`.
