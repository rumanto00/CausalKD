"""C2 stage A: PPO setting grid on ONE dev seed. Grid fixed in PREREG_CELL_PPO_C2.md:
epochs {4, 8, 16, 32} x lr {1e-3, 3e-3}; rollout 4096, minibatch 1024, clip 0.2, entropy 0.01 unchanged. System reward only,
budgets 60,000 and 1,500,000 packets. Output: cell gain (paired, all-OLLA base) and proxy for every setting and budget.
Run: python3 c2_dev.py SEED OUT.json   (dev seeds 997, 998, 999)"""
import sys, json, time, c2_common as C
seed, out = int(sys.argv[1]), sys.argv[2]; t0 = time.time(); G = C.load(seed); res = {"seed": seed, "lambda": G["lam"], "grid": {}}
for B, off in ((60_000, 0), (1_500_000, 1)):
    for ep in (4, 8, 16, 32):
        for lr in (1e-3, 3e-3):
            k = "B%d_ep%d_lr%g" % (B, ep, lr); r = C.evaluate(G["ppo"](B, G["sysr"], off, epochs=ep, lr=lr)); r.pop("cell_per")
            res["grid"][k] = r; print("%-24s cell %+.4f proxy %+.4f mcs %.2f | %.0fs" % (k, r["cell"], r["proxy"], r["mean_mcs"], time.time() - t0), flush=True)
r = C.evaluate(G["S"]["ckd"]); r.pop("cell_per"); res["ckd"] = r; print("ckd cell %+.4f proxy %+.4f" % (r["cell"], r["proxy"]))
json.dump(res, open(out, "w"), indent=1)
