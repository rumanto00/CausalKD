# Shared-cell baseline C2 (PPO, update setting chosen on dev seeds): locked result (UNREVIEWED, numerical), 20 Dec 2026.
Source test_c2/ci.txt and test_c2/s26-s30.json; prereg PREREG_CELL_PPO_C2.md (sha aaa9c877, PREREG_C2.sha256 checks OK);
main run. Selected on dev seeds 997-999 (dev_c2/SELECTED.json, sha ae66250f):
60k budget 32 epochs lr 3e-3 (dev mean cell +0.0547); 1.5M budget 16 epochs lr 1e-3 (dev mean cell +0.0318).
Test seeds 26-30, 200 paired cells. Primary = cluster bootstrap over seeds then cells (4000); secondary = cell bootstrap (2000).
C1 NOT MET: ckd - ppo_sys_60k +0.0088, cluster [-0.0055, +0.0231], cell [+0.0051, +0.0124]; per seed -0.0102, -0.0041, +0.0263, +0.0296, +0.0024.
C2 MET: ckd - ppo_sys_1500k +0.0570, cluster [+0.0306, +0.0960] (margin -0.0055); higher in 5/5 seeds.
C3 MET: ppo_own_1500k harms 160/160 OLLA users in every seed vs ckd 23-61; ckd - ppo_own_1500k +1.7614, cluster [+1.6839, +1.8390].
Consequence fixed in the prereg (C1 not met): the paper claims no advantage over PPO at equal packets; baseline C's P1 is reported only
as the untuned 4-epoch setting. C2 met: CausalKD is not worse than system-reward PPO with 25x more tried packets (and higher in 5/5 seeds).
Descriptive (not tested): at about the same cell gain, tuned ppo_sys_60k harms more OLLA users than ckd (57-95 vs 23-61 of 160) and picks
slightly higher MCS (mean 17.53 vs 17.38); per-packet proxy is about equal (ckd 0.307-0.429, ppo_sys_60k 0.303-0.433).
The tuned 1.5M arm is below the tuned 60k arm in the cell (mean MCS 17.88), consistent with review item M2 (proxy and cell rank policies differently).
Per-seed means recomputed from the JSON files match ci.txt. Locked baseline C files unchanged (PREREG_PPO.sha256 OK).
