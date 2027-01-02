"""Ablation of the label source in the shared cell (co-promotor question: objective or causal supervision?).
The objective is held fixed: every teacher scores an MCS by own bits - lambda * slots used (the CausalKD target).
Only the source of the labels changes. Reuses cell.py unchanged (exec up to its evaluation), so the simulator,
link law, lambda, the paired CausalKD teacher and student (ckd) are identical to the paper.
Arms (teacher mlp(128) -> 25 scores from the channel report; student mlp(16) distils the teacher scores, as ckd):
 ckd          : paired interventions, every MCS on the same packet, 60,000 packets (1.5M outcomes)   [paper]
 rand_log     : logs from running cells where each new transmission takes a uniformly random MCS (randomized, no confounding)
 olla_log     : logs from running all-OLLA cells (MCS chosen from report minus the OLLA offset, which is driven by past ACKs)
 eps_log      : logs from OLLA cells with 20% uniform exploration (confounded, but every MCS is tried)
 Each log arm: 1,500,000 logged packets (= ckd outcome count). Log teachers regress the observed target of the taken MCS
 (masked squared loss), same network and the same 4000 x 2048 fitting budget as the paired teacher.
Why OLLA logs are confounded: the OLLA offset rises after failures and falls after successes, so given the report it
tracks the hidden SINR of that user (its centre and AR(1) state). The hidden SINR drives both the logged MCS and the outcome.
Diagnostics: (i) partial correlation, given the report, between the logged MCS and the hidden SINR at packet start;
(ii) per teacher, mean absolute error of its 25 scores against the paired teacher on a report grid, and agreement of the argmax.
Run: python3 cell_ablation.py SEED OUT.json   (from causalkd_cell_20261218)"""
import sys, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
src = open("cell.py").read(); cut = src.index("def pol(net):")
exec(compile(src[:cut], "cell.py", "exec"))   # defines seed, NM, U, C, ATT, PHI, tbler, RATE, lam, mlp, S, T_tot, cell, LO, HI ...
NLOG = 1_500_000

def log_cell(mode, eps=0.2, n=200, g=None):
    g = g or np.random.default_rng(seed + {"rand": 11, "olla": 12, "eps": 13}[mode])
    cen = g.uniform(LO, HI, (n, U)); s = cen + g.normal(0, 3, (n, U)); off = np.zeros((n, U))
    st = np.zeros((n, U), int); comb = np.zeros((n, U)); m = np.zeros((n, U), int); q = g.random((n, U))
    rep = s + g.normal(0, 1, (n, U)); rep0 = rep.copy(); s0 = s.copy()
    R, M, B, A, H = [], [], [], [], []; cnt = 0
    while cnt < NLOG:
        pend = st > 0; order = np.argsort(-pend.astype(float) + g.random((n, U)) * .5, axis=1); serve = np.zeros((n, U), bool)
        np.put_along_axis(serve, order[:, :C], True, axis=1)
        new = serve & ~pend
        mo = np.clip(np.round(np.interp(rep - off, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1)
        rnd = g.integers(0, NM, (n, U))
        mp = rnd if mode == "rand" else (mo if mode == "olla" else np.where(g.random((n, U)) < eps, rnd, mo))
        m = np.where(new, mp, m); q = np.where(new, g.random((n, U)), q); comb = np.where(new, 0, comb)
        rep0 = np.where(new, rep, rep0); s0 = np.where(new, s, s0)
        comb = comb + serve * 10 ** (s / 10); ok = serve & (q < 1 - tbler(m, comb))
        att = st + 1; end = serve & (ok | (att >= ATT))
        R.append(rep0[end]); M.append(m[end]); B.append(ok[end] * RATE[m[end]]); A.append(att[end]); H.append(s0[end]); cnt += int(end.sum())
        st = np.where(serve, np.where(ok, 0, st + 1), st); st = np.where(st >= ATT, 0, st)
        off = off + np.where(serve & new & ok, -.1, 0) + np.where(serve & new & ~ok, .9, 0); off = np.clip(off, -8, 8)
        rep = np.where(serve, s + g.normal(0, 1, (n, U)), rep); s = cen + PHI * (s - cen) + g.normal(0, 1.5, (n, U))
    c = lambda L: np.concatenate(L)[:NLOG]
    return c(R), c(M), c(B), c(A).astype(float), c(H)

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
res = {"lambda": lam, "seed": seed, "n_logged": NLOG}; ARMS = {"ckd": S["ckd"]}
for mode in ("rand", "olla", "eps"):
    rep, m, b, a, hid = log_cell(mode); tot = b - lam * a
    T = log_teacher(rep, m, tot)
    with torch.no_grad():
        Yl = T(X); Gl = T(grid)
    ARMS[mode + "_log"] = fit(mlp(16), lambda p, i, Yl=Yl: ((p - Yl[i]) ** 2).mean())
    res["diag_" + mode] = dict(partial_corr_mcs_hidden=partial_corr(rep, m.astype(float), hid),
        mcs_used=int(len(np.unique(m))), share_top5_mcs=float(np.sort(np.bincount(m, minlength=NM))[-5:].sum() / len(m)),
        teacher_mae_vs_paired=float((Gl - Gref).abs().mean()), argmax_agree_vs_paired=float((Gl.argmax(1) == Gref.argmax(1)).float().mean()))
    print(mode, res["diag_" + mode], flush=True)
def pol(net): return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
base = cell(None)
for k, net in ARMS.items():
    with torch.no_grad(): d = cell(pol(net)) - base
    oth, mine = d[:, 1::2], d[:, 0::2]
    res[k] = dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()),
                  others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist())
    print("%-9s cell %+.4f | student %+.4f | others %+.4f harmed %d/%d" % (k, res[k]["cell"], res[k]["student_users"], res[k]["other_users"], res[k]["others_harmed"], oth.size), flush=True)
json.dump(res, open(sys.argv[2], "w"))
