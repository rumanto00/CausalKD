import json, glob, numpy as np
rb = np.random.default_rng(0)
def load(mu): return [json.load(open(f)) for f in sorted(glob.glob("test_fix/mu%d_s3?.json" % mu))]
R0, R10 = load(0), load(10)
def arr(R, sc, p, key="node"): return np.array([np.array([r[key] for r in run if r["load"] == sc and r["policy"] == p][0]) for run in R])
def ci(d):
    m = d.mean(0); b = rb.integers(0, len(m), (10000, len(m))); x = m[b].mean(1); return "%+.4f [%+.4f, %+.4f]" % (m.mean(), np.quantile(x, .025), np.quantile(x, .975))
for sc in (1.6, 1.7, 1.8):
    ck, ow, di = arr(R0, sc, "kd_total").mean(-1), arr(R0, sc, "kd_own").mean(-1), arr(R0, sc, "direct_total").mean(-1); cs = arr(R10, sc, "kd_total").mean(-1)
    print("load", sc, "| ckd-rule", ci(ck), "| ckd-own", ci(ck - ow), "| ckd-direct", ci(ck - di), "| cons-own", ci(cs - ow), "| cons-rule", ci(cs))
    h = lambda R, p: [int((x < -.002).sum()) for x in arr(R, sc, p)]; w = lambda R, p: round(float(arr(R, sc, p).min()), 3)
    print("   harmed ckd", h(R0, "kd_total"), "own", h(R0, "kd_own"), "cons", h(R10, "kd_total"), "| worst ckd", w(R0, "kd_total"), "own", w(R0, "kd_own"), "cons", w(R10, "kd_total"))
