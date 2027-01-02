"""Is an INTERVENTION needed, or are operating LOGS enough? Same teacher (128,128), same whole-ring objective, same optimiser, same distillation to the 938-parameter student.
Only the source of the effect differs:
 int          : interventions in a simulator that equals the real system (best case for CausalKD)
 int_opt/pes  : the same, but the simulator is WRONG: capacity +M / -M and delay slope -30 % / +40 %, M from argv
 wm_rule      : no simulator. A model of the system is learned from logs of the network run by its usual tuned rule, then the teacher is trained through that learned model
 wm_mix       : the same from richer logs (every ring changes to a random one of 122 rules every week)
 wm_exp       : the same from logs in which 10 % of the actions were random (this is itself an intervention on the live network)
 wm_noisy     : as wm_rule, but every logged quantity carries 5 % independent measurement noise
 q_rule, q_mix, q_exp: model-free log labels: logged 2 h cost of the ring regressed on own state and own logged action; the teacher minimises it, held near logged actions with weight lam
In favour of logs: every quantity of every node is logged (without noise, except wm_noisy); the learned model is told which variables act on which; logs cover all 200 donor rings, 54 days.
Run: python3 log_ckd.py SEED OUTBASE ARM[:param] ..."""
import os, sys, time
ARMS = sys.argv[3:]; SELF = "/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/edge"
exec(open(SELF + "/edge_ckd.py").read().split("\nP, V_ = {}, {}")[0])
exec("cand = [" + open(SELF + "/strong_rule.py").read().split("\ncand = [")[1].split("@torch.no_grad()")[0])
OUTD = os.path.dirname(os.path.abspath(__file__)); true_step = step; H = 12

def wrong_step(cap, kap, tau):
    def f(a, q, l, r):
        keep = a - l - r; last = keep + r[..., L] + l[..., Rt] + q; q = (last - cap).clamp(min=0); c = kap * q
        return q, last, (keep * c + l * (tau + c[..., L]) + r * (tau + c[..., Rt])) / a.clamp(min=1e-6)
    return f

@torch.no_grad()
def logs(kind):
    n = len(XT); sc = lam(n); A = XT * sc[:, None, None]; q = torch.zeros(n, E); last = A[:, :, 7 * D - 1]; base = torch.where(sc[:, None] < 2.75, torch.tensor([[1, 0, .9, 1., 0.]]), torch.tensor([[1, 0, .7, 1., 0.]])); R = []
    for t in range(7 * D, 61 * D):
        if (t - 7 * D) % (7 * D) == 0: cr = CT[torch.tensor(rng.integers(0, len(cand), n))] if kind == "mix" else base
        a, y, w = A[:, :, t], A[:, :, t - D], A[:, :, t - 7 * D]; l, r = srule(a, q, last, y, cr)
        if kind == "exp": ex = torch.rand(n, E) < .1; f, s = torch.rand(n, E), torch.rand(n, E); l, r = torch.where(ex, a * f * s, l), torch.where(ex, a * f * (1 - s), r)
        x = feats(a, q, last, y, w, t % D); q2, l2, c = true_step(a, q, l, r); R.append((x, a, q, l, r, q2, l2, c)); q, last = q2, l2
    R = [torch.stack(z) for z in zip(*R)]             # time x ring x node (x 11)
    if kind == "noisy": R = R[:1] + [z * torch.exp(.05 * torch.randn_like(z)) for z in R[1:]]
    return R

class Ens(nn.Module):                                 # K small networks with a linear bypass, evaluated together
    def __init__(s, d, o, K=3, h=64):
        super().__init__(); s.W = nn.ParameterList([nn.Parameter(torch.randn(K, i, j) / i ** .5) for i, j in ((d, h), (h, h), (h, o), (d, o))]); s.b = nn.ParameterList([nn.Parameter(torch.zeros(K, 1, j)) for j in (h, h, o)])
    def forward(s, x):                                # x: N x d -> K x N x o
        z = torch.relu(x @ s.W[0] + s.b[0]); z = torch.relu(z @ s.W[1] + s.b[1]); return z @ s.W[2] + s.b[2] + x @ s.W[3]

def f1_in(a, q, l, r): return torch.stack([a, q, l, r, r[..., L], l[..., Rt]], -1)
def f2_in(a, l, r, q): return torch.stack([l / a.clamp(min=1e-6), r / a.clamp(min=1e-6), q, q[..., L], q[..., Rt], a], -1)
def fit_world(Z, IT=12000):
    x, a, q, l, r, q2, l2, c = Z; X1 = f1_in(a, q, l, r).reshape(-1, 6); Y1 = torch.stack([q2, l2], -1).reshape(-1, 2); X2 = f2_in(a, l, r, q2).reshape(-1, 6); Y2 = c.reshape(-1, 1); n = len(X1); te = torch.randperm(n)[:200000]
    F1, F2 = Ens(6, 2), Ens(6, 1); op = torch.optim.Adam([*F1.parameters(), *F2.parameters()], 2e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, n, (2048,)); loss = nn.functional.smooth_l1_loss(F1(X1[i]), Y1[i].expand(3, -1, -1), beta=.1) + nn.functional.smooth_l1_loss(F2(X2[i]), Y2[i].expand(3, -1, -1), beta=.1); op.zero_grad(); loss.backward(); op.step(); sc.step()
    with torch.no_grad(): print("   learned system, error on logged transitions: queue %.4f load %.4f cost %.4f" % (*(F1(X1[te]).mean(0) - Y1[te]).abs().mean(0), (F2(X2[te]).mean(0) - Y2[te]).abs().mean()), flush=True)
    for p in [*F1.parameters(), *F2.parameters()]: p.requires_grad_(False)
    def f(a, q, l, r, beta):
        sh = a.shape; o = F1(f1_in(a, q, l, r).reshape(-1, 6)); m = o.mean(0).reshape(*sh, 2); q2, l2 = m[..., 0].clamp(min=0), m[..., 1].clamp(min=0); c = F2(f2_in(a, l, r, q2).reshape(-1, 6)); pen = 0.
        if beta: pen = beta * (o.std(0).sum(-1) + c.std(0)[..., 0]).reshape(sh)
        return q2, l2, c.mean(0).reshape(sh).clamp(min=0) + pen
    return f

def collect(T):
    M = []
    with torch.no_grad():
        for _ in range(60): roll(T, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 61)), lam(48), False, M)
        M = torch.cat(M); return M, T(M)

def q_teacher(Z, lamb, IT=12000):
    x, a, q, l, r, q2, l2, c = Z; cs = torch.cat([torch.zeros(1, *c.shape[1:2]), c.sum(-1).cumsum(0)]); G_ = (cs[H:] - cs[:-H])[..., None]; m = len(G_); X = x[:m].reshape(-1, 11); U = torch.stack([(l + r) / a.clamp(min=1e-6), l / (l + r).clamp(min=1e-9)], -1)[:m].reshape(-1, 2).clamp(0, 1); Y = G_.expand(-1, -1, E).reshape(-1, 1)
    C = nn.Sequential(nn.Linear(13, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)); op = torch.optim.Adam(C.parameters(), 1e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, len(X), (2048,)); loss = nn.functional.smooth_l1_loss(C(torch.cat([X[i], U[i]], -1)), Y[i]); op.zero_grad(); loss.backward(); op.step(); sc.step()
    for p in C.parameters(): p.requires_grad_(False)
    T = Net((128, 128)); op = torch.optim.Adam(T.parameters(), 1e-3); sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, IT)
    for _ in range(IT): i = torch.randint(0, len(X), (2048,)); o = T(X[i]); bc = ((o[:, 0] - U[i, 0]) ** 2 + U[i, 0] * (o[:, 1] - U[i, 1]) ** 2).mean(); loss = C(torch.cat([X[i], o], -1)).mean() + lamb * bc; op.zero_grad(); loss.backward(); op.step(); sc.step()
    i = torch.randperm(len(X))[:800000]; M = X[i]
    with torch.no_grad(): return T, M, T(M)

P, cache = {}, {}
for arm in ARMS:
    nm, par = (arm.split(":") + ["0"])[:2]; par = float(par); step = true_step
    if nm.startswith(("wm_", "q_")):
        k = nm.split("_")[1]
        if k not in cache: cache[k] = [logs(k), None]
        Z = cache[k][0]
    if nm.startswith("wm_"):
        if cache[k][1] is None: print(k, "logged cost", round(float(Z[7].mean()), 4), "share of steps with movement", round(float(((Z[3] + Z[4]) > 1e-6).float().mean()), 3), flush=True); cache[k][1] = fit_world(Z)
        W = cache[k][1]; step = lambda a, q, l, r: W(a, q, l, r, par)
    if nm == "int_opt": step = wrong_step(1 + par, .35, TAU)
    if nm == "int_pes": step = wrong_step(1 - par, .70, TAU)
    if nm.startswith("q_"): T, M, Y = q_teacher(Z, par); v = float("nan")
    else: T, v = train(Net((128, 128)), False); M, Y = collect(T)
    key = arm.replace(":", "@"); P["teacher_" + key] = T; P["kd_" + key] = distil(Net((24, 24)), M, Y); step = true_step
    with torch.no_grad(): tv = [np.mean([float(roll(P[p + key], XV, b, d, s, False)) for b, d, s in VB]) for p in ("teacher_", "kd_")]
    print("%-14s own validation %.4f | true cost on held-out donor rings: teacher %.4f student %.4f | %ds" % (arm, v, *tv, time.time() - t0), flush=True)
torch.save({k: v.state_dict() for k, v in P.items()}, os.path.join(OUTD, out + ".pt"))
