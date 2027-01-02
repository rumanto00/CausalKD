import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob("test_ablation/s4?.json"))]; rb = np.random.default_rng(20261222)
cp = lambda k: np.concatenate([np.array(r[k]["cell_per"]) for r in R])
def ci(d):
    b = rb.integers(0, len(d), (4000, len(d))); m = d[b].mean(1); return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))
out = {}
for a, b in [("ckd", "olla_log"), ("ckd", "eps_log"), ("ckd", "rand_log"), ("rand_log", "eps_log"), ("rand_log", "olla_log")]:
    out[a + "-" + b] = ci(cp(a) - cp(b)); print("%-18s %+.4f [%+.4f, %+.4f]" % (a + " - " + b, *out[a + "-" + b]))
mck = cp("ckd").mean(); mg = -0.10 * abs(mck); print("n seeds %d; mean ckd cell gain %.4f; A3 margin %.4f" % (len(R), mck, mg))
print("cell per seed", {k: [round(r[k]["cell"], 4) for r in R] for k in ("ckd", "rand_log", "eps_log", "olla_log")})
print("harmed per seed", {k: [r[k]["others_harmed"] for r in R] for k in ("ckd", "rand_log", "eps_log", "olla_log")})
for md in ("rand", "eps", "olla"): print("diag", md, {k: [round(r["diag_" + md][k], 4) for r in R] for k in R[0]["diag_" + md]})
A1 = all(r["diag_eps"]["partial_corr_mcs_hidden"] > 0.05 for r in R) and all(abs(r["diag_rand"]["partial_corr_mcs_hidden"]) < 0.02 for r in R)
print("A1", "MET" if A1 else "NOT MET")
print("A2", "MET" if out["rand_log-eps_log"][1] > 0 and out["ckd-eps_log"][1] > 0 else "NOT MET")
print("A3", "MET" if out["ckd-rand_log"][1] > mg else "NOT MET")
