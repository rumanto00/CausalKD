"""C2 selection rule, fixed in PREREG_CELL_PPO_C2.md. For each budget separately, pick the (epochs, lr) with the
highest mean dev cell gain over seeds 997-999; ties within 0.001 go to fewer epochs, then to the lower lr. The CausalKD result on the
dev seeds is NOT used for selection. ppo_own_1500k uses the setting selected for the 1,500,000 budget.
Run: python3 c2_select.py dev_c2 > dev_c2/SELECTED.json"""
import sys, json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/d99?.json"))]; assert [r["seed"] for r in R] == [997, 998, 999]
sel = {}
for B in (60_000, 1_500_000):
    cand = []
    for ep in (4, 8, 16, 32):
        for lr in (1e-3, 3e-3):
            k = "B%d_ep%d_lr%g" % (B, ep, lr); cand.append((float(np.mean([r["grid"][k]["cell"] for r in R])), ep, lr, k))
    top = max(c[0] for c in cand); best = sorted([c for c in cand if c[0] >= top - 0.001], key=lambda c: (c[1], c[2]))[0]
    sel[str(B)] = dict(epochs=best[1], lr=best[2], dev_mean_cell=best[0], table={c[3]: round(c[0], 4) for c in cand})
print(json.dumps(sel, indent=1))
