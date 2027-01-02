"""Shared cell with report history. State of a user seen by the controller: last report, its age, running mean of its reports, number of reports,
cell-wide channel-memory estimate, slot price. Teacher and students are trained by paired interventions on states recorded in OLLA cells.
Run: v5.py SEED OUT MODE"""
import sys, json, time, numpy as np, torch, torch.nn as nn
seed, out, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]; torch.set_num_threads(1); t0 = time.time()
L = np.load("linklaw.npz"); SD, TB, RATE = L["sinr_db"], L["tbler"], L["rate"]; NM = len(RATE); ATT = 3; LO, HI = 6., 26.; STD = 1.5 / np.sqrt(1 - .81); torch.manual_seed(seed)
PG = np.array([.4, .5, .6, .7, .8, .85, .9, .93, .95, .97, .985])
def tb(m, s): return TB[m, np.clip(np.round((10 * np.log10(np.maximum(s, 1e-6)) - SD[0]) / .25).astype(int), 0, len(SD) - 1)]
def cell(policy, U=8, C=4, phi=.9, share=.5, target=.1, n=100, Tn=3000, record=0, sd0=7):
    g = np.random.default_rng(seed + sd0); cen = g.uniform(LO, HI, (n, U)); sd = STD * np.sqrt(1 - phi ** 2); s = cen + g.normal(0, STD, (n, U)); off = np.zeros((n, U)); thr = np.zeros((n, U)); st = np.zeros((n, U), int)
    comb = np.zeros((n, U)); m = np.zeros((n, U), int); q = g.random((n, U)); rep = s + g.normal(0, 1, (n, U)); age = np.ones((n, U)); new_n = np.zeros((n, U)); f1 = np.zeros((n, U)); rx = np.zeros((n, U)); hm = rep.copy(); hn = np.ones((n, U))
    ph = np.full(n, .9); s2 = np.zeros((n, len(PG))); rows = []
    stu = (np.arange(U) % 4) < round(4 * share) if share != .5 else np.arange(U) % 2 == 0; up = np.where(stu, .1 * (1 - target) / target, .9)
    for t in range(Tn):
        pend = st > 0; order = np.argsort(-pend.astype(float) + g.random((n, U)) * .5, axis=1); serve = np.zeros((n, U), bool); np.put_along_axis(serve, order[:, :C], True, axis=1)
        new = serve & ~pend; mo = np.clip(np.round(np.interp(rep - off, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1); mp = mo
        if policy is not None:
            k = new & stu; mp = mo.copy(); pp = np.broadcast_to(ph[:, None], k.shape); mp[k] = policy(rep[k], age[k], hm[k], hn[k], pp[k]) if k.any() else 0
        if record and t % 10 == 5: k = new; pp = np.broadcast_to(ph[:, None], k.shape); rows.append(np.stack([rep[k], age[k], hm[k], hn[k], pp[k], s[k], cen[k]], 1))
        m = np.where(new, mp, m); q = np.where(new, g.random((n, U)), q); comb = np.where(new, 0, comb) + serve * 10 ** (s / 10); ok = serve & (q < 1 - tb(m, comb)); thr += ok * RATE[m]
        new_n += new; f1 += new & ~ok; rx += serve & pend; st = np.where(serve, np.where(ok, 0, st + 1), st); st = np.where(st >= ATT, 0, st); off = np.clip(off + np.where(new & ok, -.1, 0) + np.where(new & ~ok, up, 0), -8, 8)
        rn = np.where(serve, s + g.normal(0, 1, (n, U)), rep)
        d2 = (rn - rep) ** 2                                                    # channel memory: likelihood of successive report differences
        for j, f in enumerate(PG): v = 2 * STD ** 2 * (1 - f ** age) + 2; s2[:, j] += np.where(serve, d2 / v + np.log(v), 0).sum(1)
        ph = np.where(t > 50, PG[s2.argmin(1)], .9)
        hn += serve; hm += serve * (rn - hm) / np.minimum(hn, 100); rep = rn; age = np.where(serve, 1, age + 1); s = cen + phi * (s - cen) + g.normal(0, sd, (n, U))
    if record: r = np.concatenate(rows); return r[g.choice(len(r), record)]
    return thr / Tn, stu, f1, new_n, rx
g0 = np.random.default_rng(seed + 100); Z, PH = [], []
for u in (4, 8, 16, 32):
    for f in (.5, .6, .7, .8, .9, .95, .97): r = cell(None, U=u, phi=f, n=30, record=30000, Tn=1500, sd0=5000); Z.append(r); PH.append(np.full(len(r), f))
Z, PH = np.concatenate(Z), np.concatenate(PH); N = len(Z); c = Z[:, 6]; B, A, E1 = (np.zeros((N, NM), np.float32) for _ in range(3))
for _ in range(4):                                                              # paired interventions: same channel path for all 25 MCS, decoding variable integrated out
    s0 = Z[:, 5]; sd = STD * np.sqrt(1 - PH ** 2); s1 = c + PH * (s0 - c) + sd * g0.normal(size=N); s2 = c + PH * (s1 - c) + sd * g0.normal(size=N); k1 = 10 ** (s0 / 10); k2 = k1 + 10 ** (s1 / 10); k3 = k2 + 10 ** (s2 / 10)
    for k in range(NM): e = [tb(np.full(N, k), x) for x in (k1, k2, k3)]; E1[:, k] += e[0] / 4; B[:, k] += RATE[k] * (1 - e[2]) / 4; A[:, k] += (1 + e[0] + e[1]) / 4
print(seed, "data", N, round(time.time() - t0), flush=True)
def feat(r, a, hm, hn, ph): return torch.tensor(np.stack([(r - 16) / 10, np.log1p(a) / 3, (hm - 16) / 10, 1 / np.sqrt(np.minimum(hn, 100)), (ph - .8) * 4], -1), dtype=torch.float32)
X = feat(*Z[:, :5].T); X1 = feat(Z[:, 0], np.ones(N), Z[:, 0], np.ones(N), np.full(N, .9)); XA = feat(Z[:, 0], Z[:, 1], Z[:, 0], np.ones(N), np.full(N, .9)); B, A, E1 = torch.tensor(B), torch.tensor(A), torch.tensor(E1)
base = cell(None); lam = float(base[0].sum(1).mean() / 4)
def mlp(h, d, o): return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
def fit(net, loss, it, bs=2048, lr=3e-3):
    o = torch.optim.Adam(net.parameters(), lr); sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, it)
    for _ in range(it): i = torch.randint(0, N, (bs,)); l = loss(net, i); o.zero_grad(); l.backward(); o.step(); sc.step()
    return net
def teacher(X, it=12000): return fit(mlp(128, X.shape[1], 2 * NM), lambda n, i: ((n(X[i]) - torch.cat([B[i], 2 * A[i]], 1)) ** 2).mean(), it)
def score(BA, p): b, a = BA[:, :NM], BA[:, NM:].clamp(min=2) / 2; return b / a * 1.0 if p is None else b - p * lam * a
def rprice(i): return torch.rand(len(i), 1) * 1.0 + .6                          # slot price relative to the all-OLLA value, 0.6 to 1.6
def student(X, T, kind, own=False, h=16, it=12000):
    with torch.no_grad(): Yt = torch.cat([T(X[k:k + 65536]) for k in range(0, N, 65536)])
    def loss(n, i):
        p = None if own else rprice(i); S = score(Yt[i], p); O = n(torch.cat([X[i], torch.ones(len(i), 1) if own else p], 1))
        if kind == "mse": return ((O - S) ** 2).mean()
        R = S.max(1, keepdim=True).values - S; return (torch.softmax(O * 4, 1) * R).sum(1).mean() + .002 * ((O - S) ** 2).mean()   # expected regret under the teacher
    return fit(mlp(h, X.shape[1] + 1, NM), loss, it)
def run(net, p, view="full", T=False):
    def f(r, a, hm, hn, ph):
        x = feat(r, a, hm, hn, ph) if view == "full" else feat(r, a if view == "age" else np.ones_like(a), r, np.ones_like(r), np.full_like(r, .9))
        with torch.no_grad(): return (score(net(x), p) if T else net(torch.cat([x, torch.full((len(r), 1), 1. if p is None else p)], 1))).argmax(1).numpy()
    return f
def rec(r, b):
    d = r[0] - b[0]; s, o = r[1], ~r[1]; hv = o.any()
    return dict(cell=d.sum(1).tolist(), cell_abs=b[0].sum(1).tolist(), stu=[float(x) for x in d[:, s].sum(1)], stu_abs=b[0][:, s].sum(1).tolist(), oth=d[:, o].sum(1).tolist(), oth_abs=b[0][:, o].sum(1).tolist(), harmed=(d[:, o] < -.01 * b[0][:, o]).mean(1).tolist() if hv else None, harmed_stu=(d[:, s] < -.01 * b[0][:, s]).mean(1).tolist(), bler=float(r[2][:, s].sum() / r[3][:, s].sum()))
COND = {**{f"U{U}": dict(U=U) for U in (4, 8, 16, 32)}, "A1.0": dict(share=1.), "U32A1": dict(U=32, share=1.), **{f"P{f}": dict(phi=f) for f in (.5, .7, .97)}}

def target_teacher(it=12000): return fit(mlp(128, X.shape[1], NM), lambda n, i: ((torch.sigmoid(n(X[i])) - E1[i]) ** 2).mean(), it)
def run_target(net, tg):
    """conventional rule with the same inputs: the fastest MCS whose predicted first-attempt error is at most tg"""
    def f(r, a, hm, hn, ph):
        with torch.no_grad(): e = torch.sigmoid(net(feat(r, a, hm, hn, ph))).numpy()
        return np.where((e <= tg).any(1), NM - 1 - (e <= tg)[:, ::-1].argmax(1), 0)
    return f

T = teacher(X); TT = target_teacher(); XL = XA; TL = teacher(XL)
S, O = student(X, T, "mse", h=32), student(X, T, "mse", own=True, h=32); SL = student(XL, TL, "mse", h=32); print(seed, "trained", round(time.time() - t0), flush=True)
P = {"teacher": run(T, 1., T=True), "bler10": run_target(TT, .1), "bler15": run_target(TT, .15), "own": run(O, None), "last": run(SL, 1., "age"), "ckd": run(S, 1.), "ckd12": run(S, 1.2)}
TG = {"U4": .15, "U8": .12, "U16": .12, "U32": .13, "A1.0": .12, "U32A1": .13, "P0.5": .17, "P0.7": .17, "P0.97": .1}
R = {"seed": seed, "lambda": lam}
for nm, kw in COND.items():
    b = cell(None, **kw); R[nm] = {"olla": rec(b, b), "tuned": rec(cell(None, target=TG[nm], **kw), b)}
    Q = dict(P); Q.update({f"price{p}": run(S, p) for p in (.6, .8, .9, 1.1, 1.4, 1.6)} if nm in ("U8", "U32") else {})
    for k, p in Q.items(): R[nm][k] = rec(cell(p, **kw), b)
    print(seed, nm, {k: round(100 * sum(v["cell"]) / sum(v["cell_abs"]), 2) for k, v in R[nm].items()}, round(time.time() - t0), flush=True)
json.dump(R, open(out, "w")); print("done")
