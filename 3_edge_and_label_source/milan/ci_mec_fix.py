import json, glob, numpy as np
rb = np.random.default_rng(0)
def load(mu): return [json.load(open(f)) for f in sorted(glob.glob("test_fix/mu%d_s3?.json" % mu))]
R0, R10 = load(0), load(10)
def arr(R, sc, p, key="node"): return np.array([np.array([r[key] for r in run if r["load"] == sc and r["policy"] == p][0]) for run in R])
def ci(d):
    m = d.mean(0); b = rb.integers(0, len(m), (10000, len(m))); x = m[b].mean(1); return m.mean(), np.quantile(x, .025), np.quantile(x, .975)
ok = {"R1": True, "R2": True, "R3": True, "R5": True}
for sc in (1.6, 1.7, 1.8):
    ck, ow, di = arr(R0, sc, "kd_total").mean(-1), arr(R0, sc, "kd_own").mean(-1), arr(R0, sc, "direct_total").mean(-1)
    a, b = ci(ck - ow), ci(ck - di); print("load %.1f ckd-own %+.4f [%+.4f, %+.4f] | ckd-direct %+.4f [%+.4f, %+.4f]" % (sc, *a, *b))
    if sc in (1.6, 1.7) and not a[1] > 0: ok["R1"] = False
    if not b[1] > 0: ok["R2"] = False
    hs = [int((x < -.002).sum()) for x in arr(R10, sc, "kd_total")]; ho = [int((x < -.002).sum()) for x in arr(R0, sc, "kd_own")]
    print("   harmed: constrained ckd", hs, "own", ho)
    if not all(x < y for x, y in zip(hs, ho)): ok["R3"] = False
    bk = {}
    for nm, R, p in (("rule", R0, "rule"), ("own", R0, "kd_own"), ("ckd", R0, "kd_total"), ("ckd_mu10", R10, "kd_total")):
        bl, p95, fw = arr(R, sc, p, "backlog"), arr(R, sc, p, "p95"), arr(R, sc, p, "fwd"); bk[nm] = bl.mean()
        print("   %-8s backlog %6.2f min | mean site p95 %6.2f min | worst site p95 %8.1f min (median over seeds) | fwd %.3f" % (nm, bl.mean(), p95.mean(), np.median([x.max() for x in p95]), fw.mean()))
    if sc in (1.6, 1.7) and not bk["ckd"] <= 1.10 * bk["own"]: ok["R5"] = False
print({k: "MET" if v else "NOT MET" for k, v in ok.items()})
