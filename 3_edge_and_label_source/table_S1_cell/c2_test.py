"""C2 stage B: test seeds 26-30 with the PPO setting chosen on the dev seeds (dev_c2/SELECTED.json).
Arms: ckd; ppo_sys_60k, ppo_sys_1500k (reward own bits - lambda*slots); ppo_own_1500k (reward own bits). Same PPO seed offsets as
baseline C (0, 1, 2). Deterministic argmax policies; paired cells (cell.py evaluation draws); proxy reported, descriptive only.
Run: python3 c2_test.py SEED OUT.json"""
import sys, json, time, c2_common as C
seed, out = int(sys.argv[1]), sys.argv[2]; t0 = time.time(); SEL = json.load(open("dev_c2/SELECTED.json")); G = C.load(seed)
s60, s15 = SEL["60000"], SEL["1500000"]
ARMS = {"ckd": G["S"]["ckd"],
        "ppo_sys_60k": G["ppo"](60_000, G["sysr"], 0, epochs=s60["epochs"], lr=s60["lr"]),
        "ppo_sys_1500k": G["ppo"](1_500_000, G["sysr"], 1, epochs=s15["epochs"], lr=s15["lr"]),
        "ppo_own_1500k": G["ppo"](1_500_000, G["ownr"], 2, epochs=s15["epochs"], lr=s15["lr"])}
res = {"seed": seed, "lambda": G["lam"], "selected": SEL}
for k, net in ARMS.items():
    res[k] = r = C.evaluate(net)
    print("%-14s cell %+.4f | student %+.4f | others %+.4f harmed %d/%d | proxy %+.4f mcs %.2f | %.0fs" % (k, r["cell"], r["student_users"], r["other_users"], r["others_harmed"], r["n_others"], r["proxy"], r["mean_mcs"], time.time() - t0), flush=True)
json.dump(res, open(out, "w"))
