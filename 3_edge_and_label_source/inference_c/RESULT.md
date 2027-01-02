# RESULT (descriptive)
Main run: outputs in raw.txt and summary.txt.
Plain C, one decision: cell 92 vs 793 ns (8.6x), edge 127 vs 817 ns (6.4x). Batch 512: cell 13.9x, edge 11.4x.
Added after seeing the C result (not in PLAN.md): torch_batch.py, output torch_batch.txt. PyTorch one thread, batch 512: cell 14.57 vs 174.4 us (12.0x), edge 18.6 vs 163.6 us (8.8x); batch 1: 1.1x for both.
The C code is untuned: at batch 512 PyTorch runs the teacher about 2.3x faster than this C code.
In the paper the numbers are in Section VII-A, with the limits in VII-B.
