"""C2 analysis. PRIMARY: cluster bootstrap (resample the 5 seeds, then the 40 cells within each drawn seed),
4000 draws, seed 20261221, one RNG per comparison. SECONDARY: cell bootstrap as in baseline C (2000 draws) and per-seed signs.
Run: python3 ci_c2.py test_c2"""
import sys, json, numpy as np
D = sys.argv[1]; R = [json.load(open("%s/s%d.json" % (D, s))) for s in (26, 27, 28, 29, 30)]
arms = ("ckd", "ppo_sys_60k", "ppo_sys_1500k", "ppo_own_1500k")
P = {k: [np.array(r[k]["cell_per"]) for r in R] for k in arms}
def cluster(k, B=4000):
    g = np.random.default_rng(20261221); d = [P["ckd"][s] - P[k][s] for s in range(5)]; m = []
    for _ in range(B): m.append(np.mean([d[s][g.integers(0, 40, 40)].mean() for s in g.integers(0, 5, 5)]))
    return float(np.mean(np.concatenate(d))), float(np.quantile(m, .025)), float(np.quantile(m, .975))
def cellboot(k, B=2000):
    g = np.random.default_rng(20261221); d = np.concatenate(P["ckd"]) - np.concatenate(P[k]); b = d[g.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))
out = {}
for k in arms[1:]:
    out[k] = cluster(k); cb = cellboot(k); ps = [float((P["ckd"][s] - P[k][s]).mean()) for s in range(5)]
    print("ckd - %-14s %+.4f cluster [%+.4f, %+.4f] | cell [%+.4f, %+.4f] | per seed %s" % (k, *out[k], *cb, np.round(ps, 4).tolist()))
mck = float(np.mean(np.concatenate(P["ckd"]))); marg = -0.10 * abs(mck); print("mean ckd cell gain %.4f; C2 margin %.4f" % (mck, marg))
h = {k: [r[k]["others_harmed"] for r in R] for k in arms}; print("harmed per seed", h)
print("proxy per seed", {k: [round(r[k]["proxy"], 4) for r in R] for k in arms}); print("selected", json.dumps(R[0]["selected"]))
print("C1", "MET" if out["ppo_sys_60k"][1] > 0 else "NOT MET")
print("C2", "MET" if out["ppo_sys_1500k"][1] > marg else "NOT MET")
print("C3", "MET" if all(a > b for a, b in zip(h["ppo_own_1500k"], h["ckd"])) and out["ppo_own_1500k"][1] > 0 else "NOT MET")
