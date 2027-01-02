# PLAN - inference cost of teacher and student in plain C. Written 2026-12-24 before running. Descriptive, all outcomes reported.
Question: does the smaller student save time once the PyTorch call overhead is removed?
Networks: cell teacher 1-128-128-25, cell student 1-16-16-25 (random weights; timing does not depend on them);
edge teacher 11-128-128-2 and edge student 11-24-24-2 (trained weights, CESNET seed 14).
Code: one C file, float32, gcc -O3 -march=native -ffast-math, one pinned thread. Batch sizes 1, 8, 64, 512 decisions per call.
Measure: 20000 timed calls after 2000 warm-up calls (2000 calls for batch 512); median and p99 time per call. Repeated 5 times; median of repeats reported.
Check: C outputs must match PyTorch within 1e-4 (relative to max output) on 512 inputs; a deliberately corrupted weight must fail this check.
Paper: numbers go in Section VII-B whatever they show. Not claimed: energy, embedded hardware, quantized inference, feature acquisition.
