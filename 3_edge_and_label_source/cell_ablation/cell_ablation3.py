"""Ablation 3 of the label source in the shared cell: confounding with the number of exploratory packets held equal.
Same setup as cell_ablation.py and cell_ablation2.py (objective fixed: own bits - lambda * slots; teacher mlp(128), student mlp(16),
same fitting budgets; cell.py executed unchanged up to its evaluation). Seeds 51-55.
Arms:
 eps02_big     : OLLA cells with 2% uniform exploration, 14,350,000 logged packets (about 287,000 explored).
 eps02_explore : only the explored packets of those same logs (MCS drawn uniformly at random, so unconfounded given the report).
 eps20_log     : OLLA cells with 20% uniform exploration, 1,500,000 logged packets (about 287,000 explored).
 ckd           : paired interventions, as in the paper.
eps02_explore vs eps02_big: same logs; the only difference is whether the confounded OLLA-chosen packets are added.
eps20_log vs eps02_big: same number of explored packets, different share of confounded packets.
Run: python3 cell_ablation3.py SEED OUT.json   (from causalkd_cell_20261218)"""
import sys, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
src = open("cell.py").read(); cut = src.index("def pol(net):")
exec(compile(src[:cut], "cell.py", "exec"))
NLOG, NBIG = 1_500_000, 14_350_000

def log_cell(eps, tag, nlog, n=1000):
    g = np.random.default_rng(seed + tag)
    cen = g.uniform(LO, HI, (n, U)); s = cen + g.normal(0, 3, (n, U)); off = np.zeros((n, U))
    st = np.zeros((n, U), int); comb = np.zeros((n, U)); m = np.zeros((n, U), int); q = g.random((n, U))
    rep = s + g.normal(0, 1, (n, U)); rep0 = rep.copy(); s0 = s.copy(); ex0 = np.zeros((n, U), bool)
    R, M, E, B, A, H = [], [], [], [], [], []; cnt = 0
    while cnt < nlog:
        pend = st > 0; order = np.argsort(-pend.astype(float) + g.random((n, U)) * .5, axis=1); serve = np.zeros((n, U), bool)
        np.put_along_axis(serve, order[:, :C], True, axis=1)
        new = serve & ~pend
        mo = np.clip(np.round(np.interp(rep - off, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1)
        ex = g.random((n, U)) < eps; mp = np.where(ex, g.integers(0, NM, (n, U)), mo)
        m = np.where(new, mp, m); q = np.where(new, g.random((n, U)), q); comb = np.where(new, 0, comb)
        rep0 = np.where(new, rep, rep0); s0 = np.where(new, s, s0); ex0 = np.where(new, ex, ex0)
        comb = comb + serve * 10 ** (s / 10); ok = serve & (q < 1 - tbler(m, comb))
        att = st + 1; end = serve & (ok | (att >= ATT))
        R.append(rep0[end].astype(np.float32)); M.append(m[end].astype(np.int8)); E.append(ex0[end]); B.append((ok[end] * RATE[m[end]]).astype(np.float32))
        A.append(att[end].astype(np.int8)); H.append(s0[end].astype(np.float32)); cnt += int(end.sum())
        st = np.where(serve, np.where(ok, 0, st + 1), st); st = np.where(st >= ATT, 0, st)
        off = off + np.where(serve & new & ok, -.1, 0) + np.where(serve & new & ~ok, .9, 0); off = np.clip(off, -8, 8)
        rep = np.where(serve, s + g.normal(0, 1, (n, U)), rep); s = cen + PHI * (s - cen) + g.normal(0, 1.5, (n, U))
    c = lambda L: np.concatenate(L)[:nlog]
    return c(R).astype(float), c(M).astype(int), c(E), c(B).astype(float), c(A).astype(float), c(H).astype(float)

def partial_corr(rep, m, hid):
    X1 = np.c_[np.ones_like(rep), rep, rep ** 2]
    r1 = m - X1 @ np.linalg.lstsq(X1, m, rcond=None)[0]; r2 = hid - X1 @ np.linalg.lstsq(X1, hid, rcond=None)[0]
    return float(np.corrcoef(r1, r2)[0, 1])

def log_teacher(rep, m, tot, it=4000):
    Xl = torch.tensor(rep[:, None] / 30, dtype=torch.float32); Ml = torch.tensor(m); Yl = torch.tensor(tot, dtype=torch.float32)
    net = mlp(128); o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(it):
        i = torch.randint(0, len(Xl), (2048,)); p = net(Xl[i]).gather(1, Ml[i][:, None])[:, 0]
        l = ((p - Yl[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    return net

grid = torch.tensor(np.linspace(LO - 4, HI + 4, 400)[:, None] / 30, dtype=torch.float32)
with torch.no_grad(): Gref = T_tot(grid)
res = {"lambda": lam, "seed": seed, "n_big": NBIG, "n_log": NLOG}; ARMS = {"ckd": S["ckd"]}
def add(k, rep, m, tot):
    T = log_teacher(rep, m, tot)
    with torch.no_grad(): Yl = T(X); Gl = T(grid)
    ARMS[k] = fit(mlp(16), lambda pp, i, Yl=Yl: ((pp - Yl[i]) ** 2).mean())
    res["diag_" + k] = dict(n_packets=int(len(rep)), teacher_mae_vs_paired=float((Gl - Gref).abs().mean()),
                            argmax_agree_vs_paired=float((Gl.argmax(1) == Gref.argmax(1)).float().mean()))
    print(k, res["diag_" + k], flush=True)
rep, m, ex, b, a, hid = log_cell(0.02, 31, NBIG); tot = b - lam * a
res["diag_eps02"] = dict(partial_corr_mcs_hidden=partial_corr(rep, m.astype(float), hid), n_explored=int(ex.sum()),
                         partial_corr_explored_only=partial_corr(rep[ex], m[ex].astype(float), hid[ex]))
add("eps02_big", rep, m, tot); add("eps02_explore", rep[ex], m[ex], tot[ex])
del rep, m, ex, b, a, hid, tot
rep, m, ex, b, a, hid = log_cell(0.20, 32, NLOG); tot = b - lam * a
res["diag_eps20"] = dict(partial_corr_mcs_hidden=partial_corr(rep, m.astype(float), hid), n_explored=int(ex.sum()))
add("eps20_log", rep, m, tot)
print(res["diag_eps02"], res["diag_eps20"], flush=True)
def pol(net): return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
base = cell(None)
for k, net in ARMS.items():
    with torch.no_grad(): d = cell(pol(net)) - base
    oth, mine = d[:, 1::2], d[:, 0::2]
    res[k] = dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()),
                  others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist())
    print("%-14s cell %+.4f | student %+.4f | others %+.4f harmed %d/%d" % (k, res[k]["cell"], res[k]["student_users"], res[k]["other_users"], res[k]["others_harmed"], oth.size), flush=True)
json.dump(res, open(sys.argv[2], "w"))
