"""STEP 1: does the small student still beat MUCH stronger tuned rules? Real arrivals (CESNET dev institutions), modelled sharing. Networks from ../c2bc_interference_20261217/kdev (team objective, load 3.0).
Rules: 122 candidates tuned per ring on 14 days, and one rule tuned globally on donor rings."""
import sys, os
I = "/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/cint"; HERE = os.path.dirname(os.path.abspath(__file__))
src = open(I + "/cert.py").read().split("FL, ALPHA, REP")[0]; G0 = sys.argv[1]; sys.argv = ["x", I + "/kdev/s1.pt", G0, "x"]; exec(src.replace("os.path.abspath(__file__)", "'%s/cert.py'" % I))
cand = [(0, p, t, h, 0.) for p in (0, 1) for t in (.7, .8, .9, 1., 1.1) for h in (.7, .8, .9, 1., 1.1)] + [(1, p, t, k, m) for p in (0, 1) for t in (.7, .9, 1.) for k in (.5, 1., 1.5) for m in (0., .1, .2, .4)]
CT = torch.tensor(cand, dtype=torch.float32)
def srule(a, q, last, y, c):           # c: ... x 5 broadcastable; kind 0 fill spare room, kind 1 balance the two loads; p=1 also uses the neighbour's load at this time yesterday
    kind, p, trig, k, m = [c[..., i].unsqueeze(-1) for i in range(5)]; nl, nr = last[..., L], last[..., Rt]; nl = torch.where(p > 0, torch.maximum(nl, y[..., L]), nl); nr = torch.where(p > 0, torch.maximum(nr, y[..., Rt]), nr); own = a + q
    sl, sr = (k - nl).clamp(min=0), (k - nr).clamp(min=0); cap = sl + sr; x = torch.minimum(torch.minimum(a, own - trig).clamp(min=0), cap); s = torch.where(cap > 0, sl / cap.clamp(min=1e-9), torch.full_like(cap, .5)); l0, r0 = x * s, x * (1 - s)
    on = (own > trig).float(); l1, r1 = on * k * (own - nl - m).clamp(min=0) / 3, on * k * (own - nr - m).clamp(min=0) / 3; f = torch.minimum(torch.ones_like(a), a / (l1 + r1).clamp(min=1e-9)); return torch.where(kind > 0, l1 * f, l0), torch.where(kind > 0, r1 * f, r0)
@torch.no_grad()
def run(A, start, days, act, K):
    q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E)
    for t in range(start * D, (start + days) * D):
        a = A[None, :, :, t].expand(K, -1, -1); y = A[None, :, :, t - D].expand_as(a); l, r = act(a, q, last, y, A[None, :, :, t - 7 * D].expand_as(a), t % D); q, last, c = step(a, q, l, r); U += c / (days * D)
    return 1 - U
def net(N):
    def f(a, q, last, y, w, k): o = N(feats(a, q, last, y, w, k)); return a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])
    return f
NR = 60; B = rings(G[G0], NR, np.random.default_rng(1234)); DN = rings(G["donor"], 60, np.random.default_rng(4321)); nets = {}
for s in (1, 4, 5):
    sd = torch.load(f"{I}/kdev/s{s}.pt")
    for k, h, own in (("teacher", (128, 128), False), ("kd_nb", (24, 24), False), ("kd_own", (24, 24), True)): N = Net(h, own); N.load_state_dict(sd[k]); nets[(k, s)] = N
for sc in (2.0, 2.5, 3.0):
    A = B * sc; tune = run(A, 49, 14, lambda a, q, l, y, w, k: srule(a, q, l, y, CT[:, None, :]), len(cand)).mean(-1); bi = tune.argmax(0); old = tune[:25].argmax(0)
    gi = int(run(DN * sc, 49, 14, lambda a, q, l, y, w, k: srule(a, q, l, y, CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); R = {}
    for n, c in (("old tuned rule", CT[old]), ("strong rule, per ring", CT[bi]), ("strong rule, global", CT[gi][None].expand(NR, -1))): R[n] = run(A, 63, 210, lambda a, q, l, y, w, k, c=c: srule(a, q, l, y, c[None]), 1)[0]
    R["no sharing"] = run(A, 63, 210, lambda a, q, l, y, w, k: (0 * a, 0 * a), 1)[0]
    for (k, s), N in nets.items(): R[f"{k} s{s}"] = run(A, 63, 210, net(N), 1)[0]
    ref = R["strong rule, per ring"]; ref2 = R["strong rule, global"]; print("== load", sc, "global rule", cand[gi], flush=True)
    for n, u in R.items(): d = u - ref2; print("  %-22s score %.4f | vs strong global rule: mean %+.4f, rings better %2d of %d, nodes worse by >0.002 %3d of %d" % (n, u.mean(), d.mean(), (d.mean(1) > 0).sum(), NR, (d < -.002).sum(), d.numel()), flush=True)
