from pathlib import Path
import numpy as np, torch, torch.nn as nn
P=Path(__file__).resolve().parent
H0,H1,D=42,63,144
def sites():
    z = np.load(P/"bytes.npz"); X, ids = z["x"], z["ids"]; miss = np.isnan(X).mean(1); out = {}
    for i, x in zip(ids, X):
        h = x[H0 * D:H1 * D]
        if miss[list(ids).index(i)] >= .05 or np.isnan(h).mean() >= .05: continue
        q = np.nanquantile(h, .99)
        if not q > 0 or np.nanmedian(h) < .02 * q: continue      # needs steady use during the history window
        k = np.where(np.isnan(x), 0, np.arange(len(x))); np.maximum.accumulate(k, out=k); f = np.nan_to_num(x[k], nan=0.)
        out[int(i)] = np.clip(.8 * f / q, .02, 1.3)              # capacity: 99th percentile of the history fills 80% of the servers
    g = np.random.default_rng(2024).permutation(sorted(out)); return out, dict(donor=g[:60], dev=g[60:85], test=g[85:])

S,G=sites()
E=8
KAP,TAU=.5,.03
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

