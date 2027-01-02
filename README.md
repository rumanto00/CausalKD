# CausalKD: code and records for reproduction

Code and records behind "Network Utility Preservation in Compact Controllers for Shared Radio and Edge Networks" (Yuliadi Rumanto, Riri Fitri Sari, Ruki Harwahyu). All network outcomes come from simulation; only the edge arrivals are measured traffic.

## 1. Quick check (a few minutes, no training, no ns-3)

    python -m pip install numpy scipy matplotlib
    python check_all.py              # recomputes the numbers from the stored runs
    python check_all.py --selftest   # changes stored runs and shows that the check notices

## 2. Where each result comes from

| Paper | Source |
|---|---|
| Fig. 1 | `5_figures/fig1_overview.py`, `5_figures/data/overview` |
| Theorem 1, Corollary 1 | `4_lean/SlotPrice.lean` (Lean 4.26 check of the algebra) |
| Fig. 3, Fig. 6a, Tables S8 and S9, Fig. S4 | `1_shared_cell/cell_v5` |
| Fig. 4, Tables S11 and S12 | `2_ns3/first_test` (UMi, Florence), `2_ns3/san_francisco_repeat` (`RESULT1.txt`) |
| Fig. 7, Tables S13 and S14 | `2_ns3/second_test/final` (UMi), `2_ns3/san_francisco_repeat` (`RESULT2.txt`) |
| Section VI-B, cost of random trials | `2_ns3/random_trial_cost` |
| Figs. 5, 6b, 8, S1 to S3 and S5, Tables S1 to S7 | `3_edge_and_label_source` (see its README) |
| Drawing of the figures | `5_figures` |

## 3. Repeat from scratch

**Shared cell** (PyTorch, CPU; about 10 minutes per seed on one core)

    bash 1_shared_cell/rerun.sh 51      # one seed
    bash 1_shared_cell/rerun.sh         # all ten and the analysis

**ns-3** (Linux; git, g++ 11+, cmake, ninja, libeigen3-dev, libgsl-dev, libsqlite3-dev)

    bash 2_ns3/build_ns3.sh ~/siolena
    export CKD_NS3=~/siolena
    python 2_ns3/rerun.py umi 11 ckd-140         # one run of the first test, compared with the stored one
    python 2_ns3/rerun_second.py umi 3 log.S8    # one run of the second test
    python 2_ns3/rerun.py fl 12 ckd-140          # makes the ray traces first; needs sionna-rt 2.2.1
    python 2_ns3/rerun_repeat.py 1 301 ckd-140   # one San Francisco run
    python 2_ns3/rerun.py all 4                  # all UMi and Florence runs of the first test

The trained networks are included, so training is not needed for these runs. To train again: `2_ns3/training` (first test) and `2_ns3/second_test/programs` (second test: `collect2.py` makes the data, `../final/final_train.py` the networks).

**Edge**: see `3_edge_and_label_source/README.md`. It needs the public traffic archives, which are not included.

## 4. Notes

- **San Francisco**: the paper uses only `2_ns3/san_francisco_repeat`. The files `sf_*` in `first_test` and `second_test/final` are the first runs, with users and gNBs below the hilly ground. They stay there so that the locked analyses can be repeated.
- **Plans** were locked by checksum on the authors' computers, not registered publicly. Locked files are unchanged and may hold paths of the original computers; the launchers above avoid them. In the lock lists and run logs the working folder is written as `WORK`; checksums and file names are as recorded. Notes written after the runs were shortened to what concerns the results. Some plans are reading copies named `PLAN*.md`, which state the checksum of the locked original.
- **Not included** because of size: training data of the ns-3 networks (about 1.3 GB), ray traces (the scripts make both again), and the public traffic archives. `linklaw.npz` (block error table) is an input made with Sionna 2.2.0 by `3_edge_and_label_source/cell_ablation/tab.py`, which needs an adapter module that is not in this package.
- **Repeated so far** from this package or on another computer: UMi runs `11 ckd-140` (first test), `7 full.S8` and `9 log.BLER20` (second test), and San Francisco run `1 301 ckd-140` with newly traced rays, whose cell throughput agrees within 0.4%. The other runs, the training of the ns-3 networks and the edge studies from raw traffic were not repeated.
- UMi runs repeat exactly on the same platform. City runs agree closely but not exactly, because Sionna RT does not repeat traces bit for bit. Another processor, compiler or PyTorch version can change the last digits.

## 5. Versions and licences

Cell and ns-3 studies: `2_ns3/VERSIONS.txt`. Edge studies: `3_edge_and_label_source/env.txt`.
Our code: MIT (`LICENSE`). The patch in `2_ns3/lena_changes` changes SioLENA, ns-3 and 5G-LENA files, which keep their own licences (GPL-2.0 and NIST terms). Milan data: ODbL 1.0. CESNET-TimeSeries24: CC BY 4.0.
