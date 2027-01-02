# PREREG — shared-cell baseline C2 (PPO with the update setting chosen on dev seeds). Written 2026-12-20, locked before running. Results UNREVIEWED.
PI approval: chat 2026-12-20 00:51 WIB ("Kunci dan jalankan"), answering the draft shown in the task thread. Lock: PREREG_C2.sha256 over this file, c2_common.py, c2_dev.py, c2_select.py, c2_test.py, ci_c2.py, run_c2.sh.
Why: internal review review_ppo/REVIEW_PPO.md (not an outside review), item M1: baseline C's PPO had about 236 updates at 60k packets;
on dev seed 997 a 32-epoch PPO matched CausalKD. C2 asks whether P1/P2 survive a PPO whose update setting is chosen before testing.
Baseline C (PREREG_CELL_PPO.md, test_ppo/) stays as locked and is reported as the untuned setting.
Code: unchanged cell.py and the unchanged ppo() of cell_ppo.py (both exec'd by c2_common.py). Only epochs and lr vary.
Stage A, selection (dev seeds 997, 998, 999): grid epochs {4, 8, 16, 32} x lr {1e-3, 3e-3}; rollout 4096, minibatch 1024, clip 0.2,
entropy 0.01 fixed. System reward, budgets 60,000 and 1,500,000. Rule (c2_select.py): per budget, highest mean dev cell gain over the
3 dev seeds; ties within 0.001 to fewer epochs, then lower lr. CausalKD's dev results are not used. ppo_own_1500k uses the 1.5M setting.
SELECTED.json is hashed before stage B starts. No change after seeing stage B.
Stage B, test (new seeds 26-30, never used in this study): arms ckd, ppo_sys_60k, ppo_sys_1500k, ppo_own_1500k. Paired unit: cell
(40 per seed, same evaluation draws for every arm).
Primary inference: cluster bootstrap over seeds then cells, 4000 draws, seed 20261221. Secondary: cell bootstrap (2000) and per-seed signs.
C1 (same packets): ckd - ppo_sys_60k, primary 95% CI low > 0.
C2 (same outcome count): ckd - ppo_sys_1500k, primary 95% CI low > -0.10 * |mean ckd cell gain| (non-inferiority, as P2).
C3: ppo_own_1500k harms more OLLA users than ckd in all 5 seeds AND ckd - ppo_own_1500k primary CI low > 0.
Descriptive, not a test: per-packet proxy (own bits - lambda*slots) of every arm on a fresh held-out intervention set of 100,000 packets.
Consequences fixed now:
- C1 not met: the paper claims no advantage over PPO at equal packets; baseline C's P1 is reported only as the untuned 4-epoch setting.
- C1 met: the paper may say CausalKD is higher than PPO at equal packets, with PPO's update setting chosen on dev seeds from the grid above.
- C2 not met: the paper states that PPO with the system reward and 25x more tried packets matches or beats CausalKD; CausalKD's case
  then rests on C3 (externality) and training cost.
- C3 not met: no claim that an own-reward PPO harms other users.
Limits stated in advance: one-step episodes, an 8-point grid of two settings, 3 dev seeds, 5 test seeds, no recurrent state. All outcomes reported.
Before the lock: a smoke test on dev seed 996 with budgets divided by 100 checks only that the code runs; its numbers are not used.
Scheduling only (no effect on results): nice 19, one thread per process, at most 2 processes at a time, as DEV-HOME runs other studies. Smoke test dev/c2_smoke.sh on seed 996 passed (SMOKE_OK).

This is a copy for reading. It differs from the locked file `PREREG_CELL_PPO_C2.md` (SHA-256 aaa9c877edf5098fe0391921681eed3ad43aeac92ce283d308318a8b645c332c) only in how line 3 names the review; the authors keep the original.
