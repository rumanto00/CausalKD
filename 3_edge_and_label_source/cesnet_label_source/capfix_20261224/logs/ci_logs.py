import json, sys, numpy as np
R = [r for f in sys.argv[1:] for r in json.load(open(f))]; rng = np.random.default_rng(0)
def g(p, sc): return np.array([np.array(r["node"]).mean(1) for r in sorted(R, key=lambda r: r["net"]) if r["load"] == sc and r["policy"] == p])
def ci(d, b): m = d.mean(0)[b].mean(1); return "%+.4f [%+.4f, %+.4f] seeds %s" % (d.mean(), *np.quantile(m, (.025, .975)), [round(float(x), 4) for x in d.mean(1)])
MARG = {2.0: None, 2.5: .00045, 3.0: .0013, 3.5: .0031}; A = sorted({r["policy"] for r in R})
for sc in (2.0, 2.5, 3.0, 3.5):
    W = g("kd_wm_rule@1", sc); b = rng.integers(0, W.shape[1], (10000, W.shape[1])); print("== load %.1f rule %.4f, rings %d, seeds %d, margin L3 %s" % (sc, [r["rule"] for r in R if r["load"] == sc][0], W.shape[1], W.shape[0], MARG[sc]))
    for p in A:
        if not p.startswith("kd_"): continue
        d = g(p, sc); h = [int((np.array(r["node"]) < -.002).sum()) for r in R if r["load"] == sc and r["policy"] == p]; w = min(float(np.array(r["node"]).min()) for r in R if r["load"] == sc and r["policy"] == p)
        print("  %-16s minus rule  %s | rings better %s | harmed nodes %s worst %+.3f" % (p, ci(d, b), (d > 0).sum(1).tolist(), h, w))
    for n, o in (("L2 wm_rule@1 - q_rule@100", "kd_q_rule@100"), ("L3 wm_rule@1 - int", "kd_int"), ("L4 wm_rule@1 - int_opt@.1", "kd_int_opt@.1"), ("L4 wm_rule@1 - int_pes@.1", "kd_int_pes@.1"), ("   wm_rule@1 - wm_rule (no penalty)", "kd_wm_rule"), ("   wm_rule@1 - wm_noisy@1", "kd_wm_noisy@1")): print("  %-36s %s" % (n, ci(W - g(o, sc), b)))
    print("  %-36s %s" % ("L5 int - q_rule@100", ci(g("kd_int", sc) - g("kd_q_rule@100", sc), b)))
