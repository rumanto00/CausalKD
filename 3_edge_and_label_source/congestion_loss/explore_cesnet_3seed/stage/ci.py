import json, sys, numpy as np
R = json.load(open(sys.argv[1])); rng = np.random.default_rng(0)
for sc in (2.0, 2.5, 3.0, 3.5):
    g = lambda p: np.array([np.array(r["node"]).mean(1) for r in R if r["load"] == sc and r["policy"] == p]); T = g("kd_total"); b = rng.integers(0, T.shape[1], (10000, T.shape[1]))
    s = "load %.1f rule %.4f |" % (sc, [r["rule"] for r in R if r["load"] == sc][0])
    for n, d in (("CKD-rule", T), ("own-rule", g("kd_own")), ("CKD-own", T - g("kd_own")), ("CKD-direct", T - g("direct_total")), ("CKD-teacher", T - g("teacher_total"))): m = d.mean(0)[b].mean(1); s += " %s %+.4f [%+.4f, %+.4f] seeds %s |" % (n, d.mean(), *np.quantile(m, (.025, .975)), [round(float(x), 4) for x in d.mean(1)])
    h = [(np.array(r["node"]) < -.002).sum() for r in R if r["load"] == sc and r["policy"] == "kd_total"]; ho = [(np.array(r["node"]) < -.002).sum() for r in R if r["load"] == sc and r["policy"] == "kd_own"]
    print(s, "rings better than rule per seed", (T > 0).sum(1).tolist(), "harmed nodes of 480: CKD", [int(x) for x in h], "own", [int(x) for x in ho])
