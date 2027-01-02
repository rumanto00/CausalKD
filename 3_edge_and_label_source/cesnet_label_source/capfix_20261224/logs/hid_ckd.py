"""HIDDEN CONFOUNDER: does CausalKD from logs still work when the operator reacts to a load that is NOT logged?
Each node carries a hidden background load hb (another institution's real traffic, mean 0.05*G of capacity). It uses capacity: queue = (load + hb - 1)+.
The operator's rule SEES hb (it offloads more when hb is high); hb is never in the logs and never in the policy's inputs.
So high offloading in the logs goes with high queues for a reason the logs cannot show.
Arms (same teacher, objective, distillation, 938-parameter student as before):
 int          : interventions in a simulator that includes hb as a random process (the teacher still does not see hb)
 wm_rule:1    : mechanism learned from logs WITHOUT hb, uncertainty penalty 1
 wm_obs:1     : the same logs WITH hb recorded (what is lost by not logging it)
 q_rule:100   : association label from logs, as before
Train: python3 hid_ckd.py SEED OUTBASE G ARM...    Evaluate: python3 hid_ckd.py 0 OUT.json G eval RINGSEED GROUP NETS..."""
import os, sys, time, json
ARMS = sys.argv[4:]; GH = float(sys.argv[3]); SELF = "/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/edge"
exec(open(SELF + "/edge_ckd.py").read().split("\nP, V_ = {}, {}")[0])
exec("cand = [" + open(SELF + "/strong_rule.py").read().split("\ncand = [")[1].split("@torch.no_grad()")[0])
OUTD = os.path.dirname(os.path.abspath(__file__)); H = 12; HB = None

def hbr(ids, n, g): X = rings(ids, n, g); return GH * .05 * X / X.mean(-1, keepdim=True).clamp(min=1e-6)
def step(a, q, l, r):                                  # the true system, with the hidden load HB of the current step
    keep = a - l - r; last = keep + r[..., L] + l[..., Rt] + q; q = (last + HB - 1).clamp(min=0); c = KAP * q
    return q, last, (keep * c + l * (TAU + c[..., L]) + r * (TAU + c[..., Rt])) / a.clamp(min=1e-6)
true_step = step
HT = hbr(ids[:48], 200, np.random.default_rng(seed + 100)); HV = hbr(ids[48:], 24, np.random.default_rng(seed + 200))

def roll(net, X, b, d, sc, own, keep=None):
    global HB; HX = HT if X is XT else HV; n = len(b); A = X[b, :, (d - 7) * D:(d + 1) * D] * sc[:, None, None]; Hs = HX[b, :, (d - 7) * D:(d + 1) * D]; o7 = 7 * D
    q = torch.zeros(n, E); last = A[:, :, o7 - 1]; C = 0.
    for k in range(D):
        t = o7 + k; HB = Hs[:, :, t]; a = A[:, :, t]; x = feats(a, q, last, A[:, :, t - D], A[:, :, k], k); o = net(x); q, last, c = step(a, q, a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])); C = C + c / D
        if keep is not None and k % 4 == 0: keep.append(x.detach().reshape(-1, 11))
    return C.mean()

@torch.no_grad()
def logs():
    global HB; n = len(XT); sc = lam(n); A = XT * sc[:, None, None]; q = torch.zeros(n, E); last = A[:, :, 7 * D - 1]; cr = torch.where(sc[:, None] < 2.75, torch.tensor([[1, 0, .9, 1., 0.]]), torch.tensor([[1, 0, .7, 1., 0.]])); R = []
    for t in range(7 * D, 61 * D):
        HB = HT[:, :, t]; a, y, w = A[:, :, t], A[:, :, t - D], A[:, :, t - 7 * D]; l, r = srule(a, q + HB, last, y, cr)     # the operator sees the hidden load
        x = feats(a, q, last, y, w, t % D); q2, l2, c = true_step(a, q, l, r); R.append((x, a, q, l, r, q2, l2, c, HB)); q, last = q2, l2
    return [torch.stack(z) for z in zip(*R)]

class Ens(nn.Module):
    def __init__(s, d, o, K=3, h=64):
        super().__init__(); s.W = nn.ParameterList([nn.Parameter(torch.randn(K, i, j) / i ** .5) for i, j in ((d, h), (h, h), (h, o), (d, o))]); s.b = nn.ParameterList([nn.Parameter(torch.zeros(K, 1, j)) for j in (h, h, o)])
    def forward(s, x): z = torch.relu(x @ s.W[0] + s.b[0]); z = torch.relu(z @ s.W[1] + s.b[1]); return z @ s.W[2] + s.b[2] + x @ s.W[3]
def f1_in(a, q, l, r, hb=None): return torch.stack([a, q, l, r, r[..., L], l[..., Rt]] + ([hb] if hb is not None else []), -1)
def f2_in(a, l, r, q): return torch.stack([l / a.clamp(min=1e-6), r / a.clamp(min=1e-6), q, q[..., L], q[..., Rt], a], -1)
def fit_world(Z, obs, IT=12000):
    x, a, q, l, r, q2, l2, c, hb = Z; d1 = 7 if obs else 6; X1 = f1_in(a, q, l, r, hb if obs else None).reshape(-1, d1); Y1 = torch.stack([q2, l2], -1).reshape(-1, 2); X2 = f2_in(a, l, r, q2).reshape(-1, 6); Y2 = c.reshape(-1, 1); n = len(X1); te = torch.randperm(n)[:200000]
    F1, F2 = Ens(d1, 2), Ens(6, 1); op = torch.optim.Adam([*F1.parameters(), *F2.parameters()], 2e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, n, (2048,)); loss = nn.functional.smooth_l1_loss(F1(X1[i]), Y1[i].expand(3, -1, -1), beta=.1) + nn.functional.smooth_l1_loss(F2(X2[i]), Y2[i].expand(3, -1, -1), beta=.1); op.zero_grad(); loss.backward(); op.step(); sc.step()
    with torch.no_grad(): print("   learned system (obs=%s), error on logged transitions: queue %.4f load %.4f cost %.4f" % (obs, *(F1(X1[te]).mean(0) - Y1[te]).abs().mean(0), (F2(X2[te]).mean(0) - Y2[te]).abs().mean()), flush=True)
    for p in [*F1.parameters(), *F2.parameters()]: p.requires_grad_(False)
    def f(a, q, l, r, beta):
        sh = a.shape; o = F1(f1_in(a, q, l, r, HB if obs else None).reshape(-1, d1)); m = o.mean(0).reshape(*sh, 2); q2, l2 = m[..., 0].clamp(min=0), m[..., 1].clamp(min=0); c = F2(f2_in(a, l, r, q2).reshape(-1, 6)); pen = 0.
        if beta: pen = beta * (o.std(0).sum(-1) + c.std(0)[..., 0]).reshape(sh)
        return q2, l2, c.mean(0).reshape(sh).clamp(min=0) + pen
    return f
def q_teacher(Z, lamb, IT=12000):
    x, a, q, l, r, q2, l2, c, hb = Z; cs = torch.cat([torch.zeros(1, c.shape[1]), c.sum(-1).cumsum(0)]); G_ = (cs[H:] - cs[:-H])[..., None]; m = len(G_); X = x[:m].reshape(-1, 11); U = torch.stack([(l + r) / a.clamp(min=1e-6), l / (l + r).clamp(min=1e-9)], -1)[:m].reshape(-1, 2).clamp(0, 1); Y = G_.expand(-1, -1, E).reshape(-1, 1)
    C = nn.Sequential(nn.Linear(13, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)); op = torch.optim.Adam(C.parameters(), 1e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, len(X), (2048,)); loss = nn.functional.smooth_l1_loss(C(torch.cat([X[i], U[i]], -1)), Y[i]); op.zero_grad(); loss.backward(); op.step(); sc.step()
    for p in C.parameters(): p.requires_grad_(False)
    T = Net((128, 128)); op = torch.optim.Adam(T.parameters(), 1e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, len(X), (2048,)); o = T(X[i]); bc = ((o[:, 0] - U[i, 0]) ** 2 + U[i, 0] * (o[:, 1] - U[i, 1]) ** 2).mean(); loss = C(torch.cat([X[i], o], -1)).mean() + lamb * bc; op.zero_grad(); loss.backward(); op.step(); sc.step()
    i = torch.randperm(len(X))[:800000]; M = X[i]
    with torch.no_grad(): return T, M, T(M)
def collect(T):
    M = []
    with torch.no_grad():
        for _ in range(60): roll(T, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 61)), lam(48), False, M)
        M = torch.cat(M); return M, T(M)

@torch.no_grad()
def run(A, HH, start, days, act, K):
    global HB; q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E)
    for t in range(start * D, (start + days) * D):
        HB = HH[None, :, :, t]; a = A[None, :, :, t].expand(K, -1, -1); l, r = act(a, q, last, A[None, :, :, t - D].expand_as(a), A[None, :, :, t - 7 * D].expand_as(a), t % D); q, last, c = step(a, q, l, r); U += c / (days * D)
    return 1 - U
def RULE(c): return lambda a, q, l, y, w, k: srule(a, q + HB, l, y, c)           # the operator's rule sees the hidden load
def NETP(N):
    def f(a, q, last, y, w, k): o = N(feats(a, q, last, y, w, k)); return a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])
    return f

if ARMS[0] == "eval":
    RS, GR, F = int(ARMS[1]), ARMS[2], ARMS[3:]; NR = 60; B = rings(G[GR], NR, np.random.default_rng(RS)); HH = hbr(G[GR], NR, np.random.default_rng(RS + 1))
    DN = rings(G["donor"], 60, np.random.default_rng(4321)); HD = hbr(G["donor"], 60, np.random.default_rng(4322)); OUT = sys.argv[2]; res = []; rb = np.random.default_rng(0)
    for sc in (2.5, 3.0, 3.5):
        gi = int(run(DN * sc, HD, 49, 14, RULE(CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); A = B * sc; tune = run(A, HH, 49, 14, RULE(CT[:, None, :]), len(cand)).mean(-1).argmax(0)
        g = run(A, HH, 63, 210, RULE(CT[gi].view(1, 1, 5)), 1)[0]; p = run(A, HH, 63, 210, RULE(CT[tune][None]), 1)[0]; ref = g if g.mean() >= p.mean() else p
        print("== load", sc, "rule score %.4f" % ref.mean(), flush=True); P = {}
        for f in F:
            sd = torch.load(f)
            for k in sd:
                if not k.startswith("kd_"): continue
                N = Net((24, 24)); N.load_state_dict(sd[k]); d = run(A, HH, 63, 210, NETP(N), 1)[0] - ref; res.append(dict(load=sc, net=os.path.basename(f), policy=k, node=d.tolist(), rule=float(ref.mean()))); P.setdefault(k, []).append(d.mean(1).numpy())
                print("  %-10s %-14s vs rule %+.4f, rings better %2d of %d, nodes worse >0.002 %3d of %d, worst %+.3f" % (os.path.basename(f)[:-3], k, d.mean(), (d.mean(1) > 0).sum(), NR, (d < -.002).sum(), d.numel(), d.min()), flush=True)
        P = {k: np.array(v) for k, v in P.items()}; b = rb.integers(0, NR, (10000, NR))
        def ci(x): m = x.mean(0)[b].mean(1); return "%+.4f [%+.4f, %+.4f] seeds %s" % (x.mean(), *np.quantile(m, (.025, .975)), [round(float(z), 4) for z in x.mean(1)])
        for k in P: print("   %-34s %s" % (k + " - rule", ci(P[k])), flush=True)
        for a1, a2 in (("kd_wm_rule@1", "kd_int"), ("kd_wm_rule@1", "kd_q_rule@100"), ("kd_wm_obs@1", "kd_wm_rule@1"), ("kd_int", "kd_wm_rule@1"), ("kd_int", "kd_q_rule@100")):
            if a1 in P and a2 in P and P[a1].shape == P[a2].shape: print("   %-34s %s" % (a1 + " - " + a2, ci(P[a1] - P[a2])), flush=True)
    json.dump(res, open(OUT, "w")); sys.exit()

P, Z = {}, None
for arm in ARMS:
    nm, par = (arm.split(":") + ["0"])[:2]; par = float(par); step = true_step
    if nm.startswith(("wm_", "q_")) and Z is None: Z = logs(); print("logs: cost %.4f, corr(hidden load, share moved) %.3f" % (float(Z[7].mean()), float(np.corrcoef(Z[8].flatten().numpy()[::7], ((Z[3] + Z[4]) / Z[1].clamp(min=1e-6)).flatten().numpy()[::7])[0, 1])), flush=True)
    if nm.startswith("wm_"): W = fit_world(Z, nm == "wm_obs"); step = lambda a, q, l, r: W(a, q, l, r, par)
    if nm.startswith("q_"): T, M, Y = q_teacher(Z, par); v = float("nan")
    else: T, v = train(Net((128, 128)), False); M, Y = collect(T)
    key = arm.replace(":", "@"); P["teacher_" + key] = T; P["kd_" + key] = distil(Net((24, 24)), M, Y); step = true_step
    with torch.no_grad(): tv = [np.mean([float(roll(P[p + key], XV, b, d, s, False)) for b, d, s in VB]) for p in ("teacher_", "kd_")]
    print("%-12s own validation %.4f | true cost on held-out donor rings: teacher %.4f student %.4f | %ds" % (arm, v, *tv, time.time() - t0), flush=True)
torch.save({k: v.state_dict() for k, v in P.items()}, os.path.join(OUTD, out + ".pt"))
