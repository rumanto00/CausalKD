"""STEP 2b: same learner, same inputs (own + neighbour load), same budget; only the EFFECT used as the training signal differs.
 total: effect of a node's action on the whole ring (interventions in the simulator, gradient through it) -> teacher -> 938-parameter student = CausalKD
 own  : effect on the acting node's own users only; neighbours follow the current policy -> teacher -> student = KD without spill-over
 direct_total: the small student trained on the total effect without a teacher.
Checkpoint chosen on held-out DONOR rings by each method's own objective. Run: python3 edge_ckd.py SEED OUTBASE"""
import os, sys, json, time
CES = "/home/rumanto/simulator/orchestration/cesnet_traffic_20261217"; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(CES); sys.path.insert(0, CES)
import numpy as np, torch, torch.nn as nn, ces
seed, out = int(sys.argv[1]), sys.argv[2]; D, E = 144, 8; KAP, TAU = .5, .03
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


ids = np.array(G["donor"]); XT = rings(ids[:48], 200, rng); XV = rings(ids[48:], 24, rng); lam = lambda n: torch.tensor(rng.uniform(2., 3.5, n), dtype=torch.float32)
def roll(net, X, b, d, sc, own, keep=None):
    n = len(b); A = X[b, :, (d - 7) * D:(d + 1) * D] * sc[:, None, None]; o7 = 7 * D; q = torch.zeros(n, E); last = A[:, :, o7 - 1]; C = 0.; m = torch.zeros(n, E, dtype=torch.bool); m[torch.arange(n), torch.tensor(rng.integers(0, E, n))] = True
    for k in range(D):
        t = o7 + k; a = A[:, :, t]; x = feats(a, q, last, A[:, :, t - D], A[:, :, k], k); o = net(x); o = torch.where(m[..., None], o, o.detach()) if own else o; q, last, c = step(a, q, a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])); C = C + c / D
        if keep is not None and k % 4 == 0: keep.append(x.detach().reshape(-1, 11))
    return C[m].mean() if own else C.mean()
VB = [(torch.arange(24), d, torch.full((24,), s)) for d, s in ((10, 2.5), (20, 3.), (33, 3.5), (45, 3.), (55, 2.5))]
def train(net, own, IT=1500, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, IT); best = (9., None)
    for it in range(IT):
        loss = roll(net, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 61)), lam(48), own); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if it >= 600 and it % 50 == 49:
            with torch.no_grad(): v = np.mean([float(roll(net, XV, b, d, s, own)) for b, d, s in VB])
            if v < best[0]: best = (v, {k: z.clone() for k, z in net.state_dict().items()})
    net.load_state_dict(best[1]); return net, best[0]
def distil(net, M, Y):
    op = torch.optim.Adam(net.parameters(), 2e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, 6000)
    for _ in range(6000): i = torch.randint(0, len(M), (1024,)); o = net(M[i]); w = M[i][:, :1]; l = (w * ((o[:, :1] - Y[i][:, :1]) ** 2 + Y[i][:, :1] * (o[:, 1:] - Y[i][:, 1:]) ** 2)).mean(); op.zero_grad(); l.backward(); op.step(); sc.step()
    return net

P, V_ = {}, {}
for nm, own in (("total", False), ("own", True)):
    T, V_[nm] = train(Net((128, 128)), own); M = []
    with torch.no_grad():
        for _ in range(60): roll(T, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 61)), lam(48), False, M)
        M = torch.cat(M); Y = T(M)
    P["teacher_" + nm] = T; P["kd_" + nm] = distil(Net((24, 24)), M, Y); print(nm, V_[nm], round(time.time() - t0), flush=True)
P["direct_total"], V_["direct"] = train(Net((24, 24)), False); print("direct", V_["direct"], round(time.time() - t0), flush=True)
torch.save({k: v.state_dict() for k, v in P.items()}, os.path.join(HERE, out + ".pt"))
