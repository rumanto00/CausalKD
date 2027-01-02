"""K1 on cellular data: MEC sites next to gNBs share load with geographic neighbours. Load = Milan internet activity (Telecom Italia
Big Data Challenge, ODbL 1.0) summed over 4x4 squares (about 1 km); a ring = the 8 sites around a 3x3 block, in clockwise order,
so ring neighbours are physical neighbours. Spatial split: donor rings west (cols <= 12), dev north-east, test south-east; no site shared.
Days 7-33 training, 35-41 rule tuning, 42-61 evaluation (62 days available). Queue, sharing and backhaul cost model as in edge_ckd.py.
Per-site constraint: with MU > 0 (env), the ring-objective teacher pays MU * mean over sites of max(0, site cost - cost the same site has under a simple rule in the same rollout).
Train+evaluate: python3 mec.py SEED GROUP OUT.json   (trains kd_total = CausalKD, kd_own, direct_total; evaluates against the best of 122 rules)"""
import os, sys, json
SEED, GR, OUTJ = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3]); HERE = os.path.dirname(os.path.abspath(__file__)); E_ = os.path.join(HERE,"base")
import numpy as np
def MILAN():
    z = np.load(HERE + "/milan_sites.npz")["x"]; D_ = 144; site = {}
    for r in range(25):
        for c in range(25):
            x = z[r, c].astype(np.float64); h = x[7 * D_:34 * D_]; q = np.quantile(h, .99)
            if q > 0 and np.median(h) >= .02 * q: site[(r, c)] = np.clip(.8 * x / q, .02, 1.3)
    S, G = {}, dict(donor=[], dev=[], test=[]); k = 0
    for r in range(1, 24):
        for c in range(1, 24):
            p = [(r - 1, c - 1), (r - 1, c), (r - 1, c + 1), (r, c + 1), (r + 1, c + 1), (r + 1, c), (r + 1, c - 1), (r, c - 1)]
            g = "donor" if c <= 11 else ("dev" if c >= 14 and r <= 11 else ("test" if c >= 14 and r >= 14 else None))
            if g is None or any(q not in site for q in p): continue
            S[k] = np.stack([site[q] for q in p]); G[g].append(k); k += 1
    return S, {a: np.array(b) for a, b in G.items()}
src = open(E_ + "/edge_ckd.py").read().split("\nP, V_ = {}, {}")[0]
for a, b in (("S, G = ces.sites()", "S, G = MILAN()"),
             ("def rings(ids, n, g): return torch.tensor(np.array([[S[int(i)] for i in g.choice(ids, E, replace=False)] for _ in range(n)]), dtype=torch.float32)",
              "def rings(ids, n, g): return torch.tensor(np.array([S[int(i)] for i in g.choice(ids, n, replace=len(ids) < n)]), dtype=torch.float32)"),
             ("XT = rings(ids[:48], 200, rng); XV = rings(ids[48:], 24, rng)", "XT = rings(ids[:-40], 200, rng); XV = rings(ids[-40:], 24, rng)"),
             ("rng.integers(7, 61)", "rng.integers(7, 34)"), ("rng.uniform(2., 3.5, n)", "rng.uniform(1.4, 2.0, n)"), ("((10, 2.5), (20, 3.), (33, 3.5), (45, 3.), (55, 2.5))", "((12, 1.6), (18, 1.7), (24, 1.8), (30, 1.7), (33, 1.6))")):
    assert a in src, a; src = src.replace(a, b)
MU = float(os.environ.get("MU", "0"))
for a, b in (("last = A[:, :, o7 - 1]; C = 0.;", "last = A[:, :, o7 - 1]; C = 0.; qr, lr_, CR = torch.zeros(n, E), A[:, :, o7 - 1], 0.;"),
             ("; C = C + c / D\n", "; C = C + c / D\n        if MU and not own: rl, rr = rule(a, qr, lr_, 1., .9); qr, lr_, cr = step(a, qr, rl, rr); CR = CR + cr / D\n"),
             ("return C[m].mean() if own else C.mean()", "return C[m].mean() if own else C.mean() + MU * (C - CR).clamp(min=0).mean()")):
    assert a in src, a; src = src.replace(a, b)
sys.argv = ["x", SEED, "unused"]; exec(src)
src2 = open(E_ + "/edge_ckd.py").read().split("\nP, V_ = {}, {}")[1]; exec("P, V_ = {}, {}" + src2.split("torch.save(")[0].replace("rng.integers(7, 61)", "rng.integers(7, 34)"))
exec("cand = [" + open(E_ + "/strong_rule.py").read().split("\ncand = [")[1].split("@torch.no_grad()")[0])
@torch.no_grad()
def run(A, start, days, act, K):
    q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E)
    for t in range(start * D, (start + days) * D):
        a = A[None, :, :, t].expand(K, -1, -1); l, r = act(a, q, last, A[None, :, :, t - D].expand_as(a), A[None, :, :, t - 7 * D].expand_as(a), t % D); q, last, c = step(a, q, l, r); U += c / (days * D)
    return 1 - U
def RULE(c): return lambda a, q, l, y, w, k: srule(a, q, l, y, c)
def NETP(N):
    def f(a, q, last, y, w, k): o = N(feats(a, q, last, y, w, k)); return a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])
    return f
B = torch.tensor(np.array([S[int(i)] for i in G[GR if GR != "calib" else "dev"]]), dtype=torch.float32); DN = torch.tensor(np.array([S[int(i)] for i in G["donor"][-40:]]), dtype=torch.float32); res = []
print("rings: donor %d dev %d test %d" % (len(G["donor"]), len(G["dev"]), len(G["test"])), flush=True)
LOADS = [float(v) for v in os.environ.get("LOADS", "2.5,3.0,3.5").split(",")]
if GR == "calib":
    for sc in [1.0 + .1 * i for i in range(16)]:
        gi = int(run(DN * sc, 35, 7, RULE(CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); print("calib load %.1f best rule utility %.4f" % (sc, float(run(DN * sc, 42, 20, RULE(CT[gi].view(1, 1, 5)), 1)[0].mean())), flush=True)
    sys.exit()
for sc in LOADS:
    gi = int(run(DN * sc, 35, 7, RULE(CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); A = B * sc; tune = run(A, 35, 7, RULE(CT[:, None, :]), len(cand)).mean(-1).argmax(0)
    g_ = run(A, 42, 20, RULE(CT[gi].view(1, 1, 5)), 1)[0]; p_ = run(A, 42, 20, RULE(CT[tune][None]), 1)[0]; ref = g_ if g_.mean() >= p_.mean() else p_
    for k in ("kd_total", "kd_own", "direct_total"):
        d = run(A, 42, 20, NETP(P[k]), 1)[0] - ref; res.append(dict(load=sc, policy=k, node=d.tolist(), rule=float(ref.mean())))
        print("load %.1f %-12s vs rule %+.4f, rings better %3d of %d, nodes harmed >0.002 %4d of %d, worst %+.3f" % (sc, k, d.mean(), (d.mean(1) > 0).sum(), len(d), (d < -.002).sum(), d.numel(), d.min()), flush=True)
json.dump(res, open(OUTJ, "w"))
