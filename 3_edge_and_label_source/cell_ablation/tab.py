"""Tabulate the pinned Sionna SYS link law (TBLER vs flat SINR, TB rate) for the shared-cell benchmark."""
import sys, numpy as np; import os; sys.path.insert(0, os.environ.get("CKD_CELL_SRC", os.path.dirname(os.path.abspath(__file__))))
from sionna_la import adapter as A
m = A.SionnaMechanism(); S = np.arange(-10, 35.01, 0.25); M = np.array(m.mcs_indices)
B = np.array([[m.tbler(int(k), np.full((A.NUM_SYM, A.NUM_SC), 10 ** (s / 10))) for s in S] for k in M])
np.savez("linklaw.npz", sinr_db=S, mcs=M, tbler=B, rate=np.array([m.tb_rate[int(k)] for k in M]))
print(M.min(), M.max(), len(M), B.shape, [round(m.tb_rate[int(k)], 2) for k in M[::5]])
