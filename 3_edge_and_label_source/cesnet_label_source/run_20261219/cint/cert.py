"""Per-node no-harm certificate against simple tests, on a REAL-ARRIVAL, simulated-sharing ring switchback (one arm per day, backlog carried over).
Run: python3 cert.py NETS.pt GROUP OUT.json | python3 cert.py sum FILES"""
import os, sys, json, time
if sys.argv[1] == 'sum': MODE = 'sum'
else: MODE = 'run'
CES = "/home/rumanto/simulator/orchestration/cesnet_traffic_20261217"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CES); sys.argv[2:] = [os.path.abspath(x) for x in sys.argv[2:]] if MODE == 'sum' else sys.argv[2:]; os.chdir(CES)
import numpy as np, torch, torch.nn as nn, ces
netfile, group, out = sys.argv[1], (sys.argv + ['', ''])[2], (sys.argv + ['', '', ''])[3]; seed = 0; D, E = 144, 8; KAP, TAU = .5, .03
torch.set_num_threads(2); torch.manual_seed(seed); rng = np.random.default_rng(seed); S, G = ces.sites(); t0 = time.time()
L, Rt = [(i - 1) % E for i in range(E)], [(i + 1) % E for i in range(E)]
tod = torch.tensor([[np.sin(2 * np.pi * k / D), np.cos(2 * np.pi * k / D)] for k in range(D)], dtype=torch.float32)

def feats(a, q, last, y, w, k):        # own block first (7), neighbour block last (4)
    return torch.stack([a, q, last, y, w, tod[k, 0].expand_as(a), tod[k, 1].expand_as(a), last[..., L], last[..., Rt], y[..., L], y[..., Rt]], -1)
class Net(nn.Module):
    def __init__(s, h, local=False):
        super().__init__(); s.local = local; d = 7 if local else 11; l = []
        for k in h: l += [nn.Linear(d, k), nn.ReLU()]; d = k
        s.f = nn.Sequential(*l, nn.Linear(d, 2)); s.f[-1].bias.data = torch.tensor([-3., 0.])
    def forward(s, x): return torch.sigmoid(s.f(x[..., :7] if s.local else x))
def rule(a, q, last, trig, thr):
    sp = (thr - last).clamp(min=0); sl, sr = sp[..., L], sp[..., Rt]; cap = sl + sr; x = torch.minimum(torch.minimum(a, a + q - trig).clamp(min=0), cap)
    s = torch.where(cap > 0, sl / cap.clamp(min=1e-9), torch.full_like(cap, .5)); return x * s, x * (1 - s)
def step(a, q, l, r):
    keep = a - l - r; last = keep + r[..., L] + l[..., Rt] + q; q = (last - 1).clamp(min=0); c = KAP * q
    return q, last, (keep * c + l * (TAU + c[..., L]) + r * (TAU + c[..., Rt])) / a.clamp(min=1e-6)
def rings(ids, n, g): return torch.tensor(np.array([[S[int(i)] for i in g.choice(ids, E, replace=False)] for _ in range(n)]), dtype=torch.float32)

@torch.no_grad()
def sim(A, start, days, pol, Z, trig, thr):     # Z: config x ring x node x day
    K = Z.shape[0]; q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E, days)
    for d in range(days):
        for k in range(D):
            t = (start + d) * D + k; a = A[None, :, :, t].expand(K, -1, -1); l, r = rule(a, q, last, trig, thr)
            if pol is not None: o = pol(feats(a, q, last, A[None, :, :, t - D].expand_as(a), A[None, :, :, t - 7 * D].expand_as(a), k)); l, r = torch.where(Z[..., d], a * o[..., 0] * o[..., 1], l), torch.where(Z[..., d], a * o[..., 0] * (1 - o[..., 1]), r)
            q, last, c = step(a, q, l, r); U[..., d] += c / D
    return 1 - U

FL, ALPHA, REP = .9, .05, 4; FR = np.array([.05, .1, .2, .35, .5, .7, .9])
def covs(a):                           # exogenous arrivals only: ring x node x day x D -> ring x node x day x 9
    m, p, e = a.mean(-1), a.max(-1), np.maximum(a - 1, 0).mean(-1); nb = lambda v: .5 * (v[:, L] + v[:, Rt]); r = np.maximum(a.mean(1, keepdims=True) - .8, 0).mean(-1).repeat(E, 1)
    return np.stack([m, p, e, nb(m), nb(p), nb(e), a.mean(1, keepdims=True).mean(-1).repeat(E, 1), r, e * nb(m)], -1)
def gains(U, z, C, U0h, Ch):
    """day by day: predict the floored score from arrivals (ridge on all PAST days), return g = 2(2z-1)(U - m) and its largest possible loss"""
    U = np.maximum(U, FL); n = len(U); Y = list(np.maximum(U0h, FL)); X = [c for c in Ch]; g, b = np.zeros(n), np.zeros(n)
    for t in range(n):
        Xa = np.array(X); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; Q = (Xa - mu) / sd; ya = np.array(Y); w = np.linalg.solve(Q.T @ Q + 3 * np.eye(Q.shape[1]), Q.T @ (ya - ya.mean())); m = float(np.clip(ya.mean() + np.clip((C[t] - mu) / sd, -6, 6) @ w, FL, 1))
        g[t] = 2 * (2 * z[t] - 1) * (U[t] - m); b[t] = 2 * (1 - m if not z[t] else m - FL); b[t] = 2 * max(1 - m, m - FL); X.append(C[t]); Y.append(U[t])
    return g, b
def decide(G_, B_, eps):               # G_: node x day. first day each rule authorizes the whole ring
    n = G_.shape[1]; day = np.arange(1, n + 1); out = {}
    W = np.mean([np.cumprod(1 + f * (G_ + eps) / np.maximum(B_ - eps, 1e-3), 1) for f in FR], 0); cr = np.maximum.accumulate(W, 1) >= 1 / ALPHA; out["c2bc"] = cr.all(0)
    m = np.cumsum(G_, 1) / day; v = np.maximum(np.cumsum(G_ ** 2, 1) / day - m ** 2, 0) * day / np.maximum(day - 1, 1); ok = (m - 1.645 * np.sqrt(v / day) > -eps) & (day >= 14); out["t_node"] = ok.all(0)
    g = G_.mean(0); m = np.cumsum(g) / day; v = np.maximum(np.cumsum(g * g) / day - m ** 2, 0) * day / np.maximum(day - 1, 1); out["t_ringmean"] = (m - 1.645 * np.sqrt(v / day) > 0) & (day >= 14); out["t_node_fixed90"] = ok.all(0) & (day == 90)
    return {k: (int(np.flatnonzero(x)[0]) + 1 if x.any() else None) for k, x in out.items()}
def main():
    sd = torch.load(netfile); P = {}
    for k, v in sd.items():
        own = k.endswith("_own"); N = Net((128, 128) if k.startswith("teacher") else (24, 24), own); N.load_state_dict(v); P[k] = N
    NR, DAYS = 30, 210; base = rings(G[group], NR, np.random.default_rng(777)); zr = np.random.default_rng(99); rows = []
    for sc in (2.5, 3.0):
        A = base * sc; gr = [(a, b) for a in (.7, .8, .9, 1., 1.1) for b in (.7, .8, .9, 1., 1.1)]; g = torch.tensor(gr, dtype=torch.float32); n = len(gr)
        h = sim(A, 49, 14, None, torch.zeros(n, NR, E, 14, dtype=torch.bool), g[:, 0].view(n, 1, 1), g[:, 1].view(n, 1, 1)).mean((2, 3)); bst = h.argmax(0); trig, thr = g[bst, 0].view(1, NR, 1), g[bst, 1].view(1, NR, 1)
        hist = sim(A, 35, 28, None, torch.zeros(1, NR, E, 28, dtype=torch.bool), trig, thr)[0].numpy().astype("f8"); ar = A.numpy(); Ch = covs(ar[:, :, 35 * D:63 * D].reshape(NR, E, 28, D)); C = covs(ar[:, :, 63 * D:(63 + DAYS) * D].reshape(NR, E, DAYS, D))
        z = zr.random((REP, NR, DAYS)) < .5; Z = torch.zeros(2 + REP, NR, E, DAYS, dtype=torch.bool); Z[1] = True; Z[2:] = torch.tensor(z)[:, :, None, :]
        for nm in (sys.argv[4].split(",") if len(sys.argv) > 4 else P):
            U = sim(A, 63, DAYS, P[nm], Z, trig, thr).numpy().astype("f8"); F = np.maximum(U, FL); tau = (F[1] - F[0]).mean(-1); raw = (U[1] - U[0]).mean(-1); tail = (U[1] < FL).mean((-1, -2)) - (U[0] < FL).mean((-1, -2))
            for i in range(NR):
                for r in range(REP):
                    gb = [gains(U[2 + r, i, j], z[r, i], C[i, j], hist[i, j], Ch[i, j]) for j in range(E)]; G_ = np.array([x[0] for x in gb]); B_ = np.array([x[1] for x in gb])
                    rows.append(dict(load=sc, policy=nm, ring=i, rep=r, tau=tau[i].tolist(), raw=raw[i].tolist(), tail=float(tail[i]), est=G_.mean(1).tolist(), sd=float(np.median(G_.std(1))), d={str(e): decide(G_, B_, e) for e in (.005, .01)}))
            print(sc, nm, round(time.time() - t0), flush=True)
    json.dump(dict(nets=netfile, group=group, rows=rows), open(os.path.join(HERE, out), "w"))
def summary():
    R = [r for f in sys.argv[2:] for r in json.load(open(f))["rows"]]
    for sc, nm in dict.fromkeys((r["load"], r["policy"]) for r in R):
        X = [r for r in R if (r["load"], r["policy"]) == (sc, nm)]; T = np.array([r["tau"] for r in X]); Es = np.array([r["est"] for r in X]); Rw = np.array([r["raw"] for r in X])
        print("== load %.1f %s runs %d | node effect floored %+.4f raw %+.4f, switchback estimate %+.4f (bias per node sd %.4f) | median sd/day %.3f" % (sc, nm, len(X), T.mean(), Rw.mean(), Es.mean(), (Es - T).std(), np.median([r["sd"] for r in X])))
        for e in (.005, .01):
            bad = (T <= -e).any(1); mean_up = T.mean(1) > 0; s = "   tolerance %.3f: rings with a harmed node %d of %d |" % (e, bad.sum(), len(X))
            for k in ("c2bc", "t_node", "t_node_fixed90", "t_ringmean"):
                d = [r["d"][str(e)][k] for r in X]; a = np.array([x is not None for x in d]); good = ~bad
                s += " %s: ok %d/%d wrong %d/%d day %s |" % (k, (a & good).sum(), good.sum(), (a & bad).sum(), bad.sum(), ("%.0f" % np.median([x for x, g in zip(d, good) if x and g]) if (a & good).any() else "-"))
            print(s)
summary() if MODE == "sum" else main()
