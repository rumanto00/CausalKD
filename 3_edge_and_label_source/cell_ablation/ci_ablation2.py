import json, glob, numpy as np
R = [json.load(open(f)) for f in sorted(glob.glob("test_ablation2/s*.json"))]; rb = np.random.default_rng(20261223)
cp = lambda k: np.concatenate([np.array(r[k]["cell_per"]) for r in R])
def ci(d):
    b = rb.integers(0, len(d), (4000, len(d))); m = d[b].mean(1); return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))
out = {}
for a, b in [("ckd", "eps02_log"), ("eps02_ipw", "eps02_log"), ("eps20_ipw", "eps20_log"), ("ckd", "eps02_ipw"), ("ckd", "eps20_ipw"), ("ckd", "eps20_log")]:
    out[a + "-" + b] = ci(cp(a) - cp(b)); print("%-22s %+.4f [%+.4f, %+.4f]" % (a + " - " + b, *out[a + "-" + b]))
K = ("ckd", "eps02_log", "eps02_ipw", "eps20_log", "eps20_ipw")
print("n seeds", len(R)); print("cell per seed", {k: [round(r[k]["cell"], 4) for r in R] for k in K})
print("harmed per seed", {k: [r[k]["others_harmed"] for r in R] for k in K})
for d in ("eps02", "eps20", "eps02_log", "eps02_ipw", "eps20_log", "eps20_ipw"):
    print("diag", d, {k: [round(r["diag_" + d][k], 4) for r in R] for k in R[0]["diag_" + d]})
B1 = all(r["diag_eps02"]["partial_corr_mcs_hidden"] > 0.15 for r in R) and out["ckd-eps02_log"][1] > 0
print("B1", "MET" if B1 else "NOT MET"); print("B2", "MET" if out["eps02_ipw-eps02_log"][1] > 0 else "NOT MET")
