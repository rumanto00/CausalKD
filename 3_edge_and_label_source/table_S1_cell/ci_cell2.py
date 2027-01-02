import json, sys, numpy as np
R = [json.load(open(f)) for f in sys.argv[1:]]; rb = np.random.default_rng(0)
def a(k): return np.concatenate([np.array(r[k]["cell_per"]) for r in R])
c = a("ckd_safe1"); b = rb.integers(0, len(c), (10000, len(c)))
for n, d in (("safe1 cell", c), ("safe1 - kd_eff", c - a("kd_eff")), ("safe1 - ckd", c - a("ckd"))): m = d[b].mean(1); print("%-15s %+.4f [%+.4f, %+.4f]" % (n, d.mean(), *np.quantile(m, (.025, .975))))
for k in ("ckd_safe1", "ckd", "kd_eff", "pd_eff"): print(k, "cell", [round(r[k]["cell"], 4) for r in R], "own users", [round(r[k]["student_users"], 4) for r in R], "others", [round(r[k]["other_users"], 4) for r in R], "harmed", [r[k]["others_harmed"] for r in R])
