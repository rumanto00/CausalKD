# San Francisco with heights above the ground (28 December 2026)
The San Francisco scene has hills (ground at 0 to 104 m). The first runs of both tests placed the gNB at 25 m and the users at 1.5 m above zero, which is below the ground: 17 of 17 gNBs and 529 of 544 users in the first test, 17 of 17 and 536 of 544 in the second. Those runs are withdrawn. This folder holds the repeat at 34 new sites, and all San Francisco numbers of the paper come from here. The ground of the Florence, Munich and Etoile scenes is flat, so their runs stand.

| File | Content |
|---|---|
| `KRITERIA.md` | What changed (geometry only) and what did not; written after the withdrawn results were known |
| `LOCK`, `LOCK_TRACES` | Checksums taken before the first new trace, and of the traces before the first controller run. Paths are those of the original computer |
| `rt_terrain.py`, `check_site.py` | Ray tracing with heights above the ground; separate check of the heights |
| `run.py` | Traces and runs as executed |
| `sites/` | User positions and speeds, and node positions with heights, for every site |
| `analysis1/`, `analysis2/` | Runs (`raw/`) and the unchanged analysis programs of the first (sites 301-317) and second test (sites 401-417) |
| `RESULT1.txt`, `RESULT2.txt` | Output of the two programs. "INCOMPLETE" for UMi and Florence is expected: those runs are in `../first_test` |
| `traces.jsonl`, `runs.jsonl` | Record of all 34 sites and 391 runs; none failed |

Repeat the analysis: `python analysis1/final_analysis.py`. Repeat a run: `../rerun_repeat.py`.
