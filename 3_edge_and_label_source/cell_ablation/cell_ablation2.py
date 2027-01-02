"""Ablation 2 of the label source in the shared cell: separates confounding from missing action coverage.
Same setup as cell_ablation.py (objective fixed: own bits - lambda * slots; teacher mlp(128), student mlp(16), same budgets;
cell.py executed unchanged up to its evaluation). New seeds 46-50.
Arms (all from OLLA cells, 1,500,000 logged packets each):
 eps02_log : OLLA with 2% uniform exploration. Every MCS is tried, but almost all actions follow OLLA (strong confounding).
 eps02_ipw : the same logs, teacher fitted with inverse-propensity weights 1/p(a | report, OLLA offset), self-normalized, no clipping.
 eps20_log : OLLA with 20% exploration (as in ablation 1), and eps20_ipw: the same with inverse-propensity weights.
 ckd       : paired interventions, as in the paper.
The logging propensity is known exactly: p(a) = (1-eps) 1[a = OLLA choice] + eps/25. The OLLA choice depends only on the report and
the logged offset, so weighting by 1/p removes the dependence of the action on the hidden SINR given the report.
Run: python3 cell_ablation2.py SEED OUT.json   (from causalkd_cell_20261218)"""
import sys, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
src = open("cell.py").read(); cut = src.index("def pol(net):")
exec(compile(src[:cut], "cell.py", "exec"))
NLOG = 1_500_000

def log_cell(eps, tag, n=200):
    g = np.random.default_rng(seed + tag)
    cen = g.uniform(LO, HI, (n, U)); s = cen + g.normal(0, 3, (n, U)); off = np.zeros((n, U))
    st = np.zeros((n, U), int); comb = np.zeros((n, U)); m = np.zeros((n, U), int); q = g.random((n, U))
    rep = s + g.normal(0, 1, (n, U)); rep0 = rep.copy(); s0 = s.copy(); mo0 = np.zeros((n, U), int)
    R, M, MO, B, A, H = [], [], [], [], [], []; cnt = 0
    while cnt < NLOG:
        pend = st > 0; order = np.argsort(-pend.astype(float) + g.random((n, U)) * .5, axis=1); serve = np.zeros((n, U), bool)
        np.put_along_axis(serve, order[:, :C], True, axis=1)
        new = serve & ~pend
        mo = np.clip(np.round(np.interp(rep - off, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1)
        mp = np.where(g.random((n, U)) < eps, g.integers(0, NM, (n, U)), mo)
        m = np.where(new, mp, m); q = np.where(new, g.random((n, U)), q); comb = np.where(new, 0, comb)
        rep0 = np.where(new, rep, rep0); s0 = np.where(new, s, s0); mo0 = np.where(new, mo, mo0)
        comb = comb + serve * 10 ** (s / 10); ok = serve & (q < 1 - tbler(m, comb))
        att = st + 1; end = serve & (ok | (att >= ATT))
        R.append(rep0[end]); M.append(m[end]); MO.append(mo0[end]); B.append(ok[end] * RATE[m[end]]); A.append(att[end]); H.append(s0[end]); cnt += int(end.sum())
        st = np.where(serve, np.where(ok, 0, st + 1), st); st = np.where(st >= ATT, 0, st)
        off = off + np.where(serve & new & ok, -.1, 0) + np.where(serve & new & ~ok, .9, 0); off = np.clip(off, -8, 8)
        rep = np.where(serve, s + g.normal(0, 1, (n, U)), rep); s = cen + PHI * (s - cen) + g.normal(0, 1.5, (n, U))
    c = lambda L: np.concatenate(L)[:NLOG]
    return c(R), c(M), c(MO), c(B), c(A).astype(float), c(H)

def partial_corr(rep, m, hid):
    X1 = np.c_[np.ones_like(rep), rep, rep ** 2]
    r1 = m - X1 @ np.linalg.lstsq(X1, m, rcond=None)[0]; r2 = hid - X1 @ np.linalg.lstsq(X1, hid, rcond=None)[0]
    return float(np.corrcoef(r1, r2)[0, 1])

def log_teacher(rep, m, tot, w=None, it=4000):
    Xl = torch.tensor(rep[:, None] / 30, dtype=torch.float32); Ml = torch.tensor(m); Yl = torch.tensor(tot, dtype=torch.float32)
    W = torch.ones(len(Xl)) if w is None else torch.tensor(w / w.mean(), dtype=torch.float32)
    net = mlp(128); o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(it):
        i = torch.randint(0, len(Xl), (2048,)); p = net(Xl[i]).gather(1, Ml[i][:, None])[:, 0]
        l = (W[i] * (p - Yl[i]) ** 2).sum() / W[i].sum(); o.zero_grad(); l.backward(); o.step()
    return net

grid = torch.tensor(np.linspace(LO - 4, HI + 4, 400)[:, None] / 30, dtype=torch.float32)
with torch.no_grad(): Gref = T_tot(grid)
res = {"lambda": lam, "seed": seed, "n_logged": NLOG}; ARMS = {"ckd": S["ckd"]}
for eps, tag in ((0.02, 21), (0.20, 22)):
    rep, m, mo, b, a, hid = log_cell(eps, tag); tot = b - lam * a
    p = (1 - eps) * (m == mo) + eps / NM; w = 1.0 / p
    name = "eps%02d" % round(100 * eps)
    for k, ww in ((name + "_log", None), (name + "_ipw", w)):
        T = log_teacher(rep, m, tot, ww)
        with torch.no_grad(): Yl = T(X); Gl = T(grid)
        ARMS[k] = fit(mlp(16), lambda pp, i, Yl=Yl: ((pp - Yl[i]) ** 2).mean())
        res["diag_" + k] = dict(teacher_mae_vs_paired=float((Gl - Gref).abs().mean()), argmax_agree_vs_paired=float((Gl.argmax(1) == Gref.argmax(1)).float().mean()))
    res["diag_" + name] = dict(partial_corr_mcs_hidden=partial_corr(rep, m.astype(float), hid), share_explored=float((m != mo).mean()),
                               max_weight=float(w.max()), ess_fraction=float(w.sum() ** 2 / (w ** 2).sum() / len(w)))
    print(name, res["diag_" + name], res["diag_" + name + "_log"], res["diag_" + name + "_ipw"], flush=True)
def pol(net): return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
base = cell(None)
for k, net in ARMS.items():
    with torch.no_grad(): d = cell(pol(net)) - base
    oth, mine = d[:, 1::2], d[:, 0::2]
    res[k] = dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()),
                  others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist())
    print("%-10s cell %+.4f | student %+.4f | others %+.4f harmed %d/%d" % (k, res[k]["cell"], res[k]["student_users"], res[k]["other_users"], res[k]["others_harmed"], oth.size), flush=True)
json.dump(res, open(sys.argv[2], "w"))
