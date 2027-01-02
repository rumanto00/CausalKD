"""Guarded gate + monitoring on REAL ISP traffic (CESNET-TimeSeries24, institutions). The server-scaling decision and its utility are still modelled.
Days 0-62: donor training data. Days 42-62: each recipient's own history (rule tuning, local adaptation). Days 63-279: deployment.
Run: python3 ces.py SPLIT SEED OUT.json   (SPLIT dev|test) | python3 ces.py sum FILES..."""
import sys, os, json, time
sys.path.insert(0, "/home/rumanto/simulator/orchestration/c2bc_kd_capacity_20261217")
import numpy as np, torch
import cap_v2 as V, gate2 as G2, gate3 as G3
D, B, DELTA = V.D, G2.B, V.DELTA; H0, H1, END = 42, 63, 280; ETA = .05 / 12
LIM = B - (V.H + 1) * V.W_S / D
_old = V.rules
def rules(X):
    """Stronger incumbent: the simulator's rules plus wider margins, recent maximum, yesterday/last-week window, mixtures, and a fixed number of servers."""
    o = _old(X); C = V.C; n = len(X); r6 = X[:, :6].max(1); r3 = X[:, :3].max(1); sea = np.maximum(X[:, 6:9].max(1), X[:, 9]); av = X[:, :6].mean(1); sm = X[:, 6:10].mean(1)
    L = dict(reactive=X[:, 0], max3=r3, max6=r6, mean6=av, season=sea, seasonmean=sm, both=np.maximum(r3, sea), mix=.5 * av + .5 * sm)
    for k, v in L.items():
        for m in np.arange(-.3, 2.01, .1): o[(k + "*", m)] = np.clip(np.ceil(v * (1 + m) * C), 1, C).astype(int) - 1
    for c in range(C): o[("static", c + 1)] = np.full(n, c)
    return o
V.rules = rules

def sites():
    z = np.load("bytes.npz"); X, ids = z["x"], z["ids"]; miss = np.isnan(X).mean(1); out = {}
    for i, x in zip(ids, X):
        h = x[H0 * D:H1 * D]
        if miss[list(ids).index(i)] >= .05 or np.isnan(h).mean() >= .05: continue
        q = np.nanquantile(h, .99)
        if not q > 0 or np.nanmedian(h) < .02 * q: continue      # needs steady use during the history window
        k = np.where(np.isnan(x), 0, np.arange(len(x))); np.maximum.accumulate(k, out=k); f = np.nan_to_num(x[k], nan=0.)
        out[int(i)] = np.clip(.8 * f / q, .02, 1.3)              # capacity: 99th percentile of the history fills 80% of the servers
    g = np.random.default_rng(2024).permutation(sorted(out)); return out, dict(donor=g[:60], dev=g[60:85], test=g[85:])

def main(split, seed, out):
    t0 = time.time(); torch.manual_seed(seed); torch.set_num_threads(2); S, G = sites(); dx, dq = [], []
    for i in G["donor"]:
        X, y = V.feats(S[int(i)][:H1 * D]); dx.append(X); dq.append(V.util(y))
    dx, dq = np.concatenate(dx), np.concatenate(dq); T = V.fit(V.mlp((256, 256, 256)), dx, dq, 12000, seed); qd = V.q(T, dx); St = V.fit(V.mlp(V.STU), dx, qd, 12000, seed); rows = []
    for i in G[split]:
        x = S[int(i)]; Xh, yh = V.feats(x[H0 * D:H1 * D]); Uh = V.util(yh); ih = np.arange(len(yh)); R = V.rules(Xh); best = max(R, key=lambda k: Uh[ih, R[k]].mean())
        adv = Uh - Uh.mean(1, keepdims=True); r = int(round(len(dx) / len(Xh) / 8))
        A = V.fit(V.mlp(V.STU), np.concatenate([dx, np.repeat(Xh, r, 0)]), np.concatenate([qd, np.repeat(.5 * V.q(T, Xh) + .5 * adv, r, 0)]), 12000, seed + int(i))
        X, y = V.feats(x[(H1 - 7) * D:]); n = len(y) // D; U = V.util(y); j = np.arange(len(y)); b = U[j, V.rules(X)[best]]; row = dict(site=int(i), seed=seed, rule="%s+%.2f" % best, days=n, perfect=float((U.max(1) - b).mean()), m={})
        for nm, m in (("teacher", T), ("general", St), ("adapted", A)):
            du = (U[j, V.act(m, X)] - b)[:n * D].reshape(n, D); d = G2.guard(du, LIM).mean(1); raw = du.mean(1); row["m"][nm] = dict(raw=raw.round(6).tolist(), d=d.round(6).tolist(), s=G3.score(d, raw, ETA))
        rows.append(row)
    json.dump(dict(split=split, seed=seed, groups={k: len(v) for k, v in G.items()}, seconds=round(time.time() - t0), rows=rows), open(out, "w"))

def summary(files):
    F = [json.load(open(f)) for f in files]; R = [r for f in F for r in f["rows"]]; N = len(R); print("groups", F[0]["groups"], "site-seeds", N, "days", R[0]["days"], "sec", [f["seconds"] for f in F], "headroom of perfect choice %.4f" % np.mean([r["perfect"] for r in R]))
    for m in ("teacher", "general", "adapted"):
        M = [r["m"][m] for r in R]; raw = np.array([x["raw"] for x in M]); d = np.array([x["d"] for x in M]); t = d.mean(1); bad = raw <= -.01
        pp = bad[:, :-1].sum(); cl = (bad[:, :-1] & bad[:, 1:]).sum() / max(pp, 1); good = raw.mean(1) > DELTA
        print("==", m, "raw %.4f guarded %.4f | harmful sites (raw<0) %d, worthwhile (guarded>delta) %d, between %d" % (raw.mean(), t.mean(), (raw.mean(1) < 0).sum(), (t > DELTA).sum(), ((t <= DELTA) & (raw.mean(1) >= 0)).sum()))
        print("   bad days (<= -0.01): all %.3f, at worthwhile-on-average sites %.3f, P(bad|bad yesterday) %.2f, days at guard floor (<= -0.02) %.3f" % (bad.mean(), bad[good].mean() if good.any() else 0, cl, (d <= -.02).mean()))
        half = d.shape[1] // 2; a, b = d[:, :half].mean(1), d[:, half:].mean(1); print("   first half worthwhile %d, of these second half <0: %d, <=delta: %d" % ((a > DELTA).sum(), ((a > DELTA) & (b < 0)).sum(), ((a > DELTA) & (b <= DELTA)).sum()))
        for n in ["on_raw", "on_guard"] + list(G3.POL):
            Z = [x["s"][n] for x in M]; s = "   %-10s gain %+.5f  site total: worst %+.2f, 5%% quantile %+.2f" % (n, np.mean([z["gain"] for z in Z]), min(z["worst"] for z in Z), np.quantile([z["worst"] for z in Z], .05))
            if n in G3.POL:
                f = [(dd[z["on"][0]:].mean(), z["on"][0]) for z, dd in zip(Z, d) if z["on"]]
                s += " | activated %d, withdrawals %d, median first day %s, future mean after first activation <0: %d, <=delta: %d; activated at harmful sites %d" % (len(f), sum(len(z["off"]) for z in Z), np.median([q for _, q in f]) if f else None, sum(v < 0 for v, _ in f), sum(v <= DELTA for v, _ in f), sum(bool(z["on"]) and rr.mean() < 0 for z, rr in zip(Z, raw)))
            print(s)

if __name__ == "__main__":
    if sys.argv[1] == "sum": summary(sys.argv[2:])
    else: main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
