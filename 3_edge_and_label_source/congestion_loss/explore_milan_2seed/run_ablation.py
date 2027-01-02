"""DEV-ONLY exploratory 4-arm ablation of Pak Ruki's congestion_distillation_loss on Milan/edge.

Method (one process per seed, MU=0):
  1. Exec the LOCKED stage chain exactly as stage/mec_fix.py does (patched mec.py source with the
     uncapped-cost FIX, cut before the eval loop). This trains, in-memory and unmodified,
     P = {teacher_total, kd_total, teacher_own, kd_own, direct_total} -- the locked students.
  2. Collect a ring-level distillation buffer ONCE with the teacher_total (no_grad), mirroring the
     locked collection RNG consumption: 60 teacher rollouts, features kept every 4th step,
     storing per kept step: x [n,E,11], queue_before [n,E], teacher outputs o_t [n,E,2],
     teacher left/right forwarding l_t,r_t [n,E]. Shared verbatim by ALL arms.
  3. Train 5 small students Net((24,24)) with IDENTICAL init, identical window minibatches,
     identical Adam/cosine schedule; only the loss differs (locked kd_loss formula + congestion
     terms via congestion_distillation_loss):
       baseline_kd      alpha=- fw=0.0 qw=0.0   (pure locked kd_loss; zero-weight control)
       cong_flow_only   alpha=1.0 fw=1.0 qw=0.0
       cong_queue_only  alpha=0.0 fw=0.0 qw=1.0
       cong_full        alpha=1.0 fw=1.0 qw=1.0
     queue_after is produced by the DIFFERENTIABLE one-step ring simulator on student flows;
     teacher flows are detached; queue_limit = 1.0 slot (= 10 min of site capacity; see record).
  4. Evaluate every arm plus locked anchors (kd_total/kd_own/direct_total/rule) on the 100 test
     rings at loads 1.6/1.7/1.8 over test days 42-61 with run_ops VERBATIM from stage/mec_fix.py
     (uncapped cost model), against the same best-of-rule reference as mec_fix.
  5. Report per (arm, load): mean d-util vs reference rule, harmed sites (d < -0.002), worst-site
     d, utility mean, backlog mean, p95 (site-mean and worst-site), fwd share; plus held-out
     teacher-student gap (locked kd_loss value and raw flow MSE) on buffer episodes held out
     from all arms' training.

Writes ONLY under the ablation directory (out/, logs/). Never writes to stage/ or any existing dir.
"""
import os, sys, json, time, argparse

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_test_20261223"
STAGE = HERE + "/stage"
sys.path.insert(0, HERE)
import numpy as np
import torch
from congestion_loss import congestion_distillation_loss, ring_flows, ring_step_queue

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--mu", type=float, default=0.0)
ap.add_argument("--out", default=HERE + "/out")
ap.add_argument("--smoke", action="store_true", help="tiny scales for end-to-end validation only")
args = ap.parse_args()
SEED, MU = args.seed, args.mu
OUTJ = os.path.abspath("%s/ablation_s%d.json" % (args.out, SEED))
SCL = 0.05 if args.smoke else 1.0   # global scale for smoke runs

os.environ["MU"] = str(MU)
os.environ["LOADS"] = "1.6,1.7,1.8"
sys.argv = ["run_ablation.py", str(SEED), "test", "/tmp/unused_out_ablation.json"]

# ---------------- 1. locked stage exec chain (mec_fix.py recipe, verbatim patches) ----------------
t0 = time.time()
src = open(STAGE + "/mec.py").read()
src = src.replace('HERE = os.path.dirname(os.path.abspath(__file__))', 'HERE = "%s"' % STAGE)
FIX = (("c = (KAP * q).clamp(max=1)", "c = KAP * q"),
       ("(TAU + c[..., L]).clamp(max=1)", "(TAU + c[..., L])"),
       ("(TAU + c[..., Rt]).clamp(max=1)", "(TAU + c[..., Rt])"))
inj = "MU = float(os.environ.get(\"MU\", \"0\"))"
assert inj in src
src = src.replace(inj, inj + "\nfor _a, _b in %r:\n    assert _a in src, _a; src = src.replace(_a, _b)" % (FIX,))
if SCL < 1.0:   # smoke-only: inject tiny-budget patches into mec.py's own edge_ckd replace list
    anchor = '("rng.uniform(2., 3.5, n)", "rng.uniform(1.4, 2.0, n)")'
    assert anchor in src
    src = src.replace(anchor, anchor + ", (\"IT=1500, lr=1e-3\", \"IT=30, lr=1e-3\"), "
                     "(\"if it >= 600 and it % 50 == 49:\", \"if it >= 25 and it % 10 == 9:\"), "
                     "(\"for _ in range(6000):\", \"for _ in range(60):\")")
cut = src.index("for sc in LOADS:")
G = {"__file__": STAGE + "/mec_fix.py", "__name__": "__main__"}   # edge_ckd's HERE resolves via __file__ -> STAGE, as in locked runs
exec(compile(src[:cut], "mec.py", "exec"), G)
globals().update(G)
SEED, OUTJ = int(args.seed), os.path.abspath("%s/ablation_s%d.json" % (args.out, args.seed))  # mec.py's exec shadows these names; restore ours
print("stage exec done, P keys: %s, rings test=%d donor=%d (%.0fs)" % (
    sorted(k for k in P.keys()), len(B), len(DN), time.time() - t0), flush=True)

# run_ops VERBATIM from stage/mec_fix.py (text between run_ops def and its eval loop)
mf = open(STAGE + "/mec_fix.py").read()
run_ops_src = "@torch.no_grad()\ndef run_ops" + mf.split("@torch.no_grad()\ndef run_ops")[1].split("res = []")[0]
exec(run_ops_src, globals())

# ---------------- 2. shared ring-level buffer from teacher_total ----------------
HWIN = 8            # consecutive kept steps per window (kept every 4th simulator step)
JWIN = 8            # windows per minibatch -> B = JWIN*48 ring-states, H = HWIN
N_TRAIN_EP = 54     # of 60 collection episodes; last 6 held out for gap metrics
QLIMIT = 1.0        # slot units; 1 slot = 10 minutes of site capacity (see record)

@torch.no_grad()
def roll_collect(net, X, b, d, sc):
    """Mirror of locked roll(own=False) RNG consumption + ring-level recording, kept steps k%4==0."""
    n = len(b); A = X[b, :, (d - 7) * D:(d + 1) * D] * sc[:, None, None]; o7 = 7 * D
    q = torch.zeros(n, E); last = A[:, :, o7 - 1]; m = torch.zeros(n, E, dtype=torch.bool)
    m[torch.arange(n), torch.tensor(rng.integers(0, E, n))] = True          # same draw as locked roll
    XS, QS, OS, LS, RS = [], [], [], [], []
    for k in range(D):
        t = o7 + k; a = A[:, :, t]
        x = feats(a, q, last, A[:, :, t - D], A[:, :, k], k)
        o = net(x)
        l, r = a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1])
        qb = q                                                              # queue_before (pre-step)
        q, last, c = step(a, q, l, r)
        if k % 4 == 0:
            XS.append(x.detach()); QS.append(qb.detach()); OS.append(o.detach()); LS.append(l.detach()); RS.append(r.detach())
    return (torch.stack(XS), torch.stack(QS), torch.stack(OS), torch.stack(LS), torch.stack(RS))  # [S',n,...]

t1 = time.time()
n_ep = max(2, int(round(60 * SCL)))
EPS = []
Tnet = P["teacher_total"]
for _ in range(n_ep):
    EPS.append(roll_collect(Tnet, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 34)), lam(48)))
NE, NS_, NR = len(EPS), EPS[0][0].shape[0], EPS[0][0].shape[2]
Xb_all = torch.stack([e[0] for e in EPS])   # [NE,S,n,E,11]
Qb_all = torch.stack([e[1] for e in EPS])
O_all  = torch.stack([e[2] for e in EPS])
L_all  = torch.stack([e[3] for e in EPS])
R_all  = torch.stack([e[4] for e in EPS])
print("buffer: %d episodes x %d kept steps x %d rings x E=%d (train %d, heldout %d) %.0fs" % (
    NE, NS_, NR, E, min(NE, N_TRAIN_EP if SCL == 1.0 else max(1, int(NE * 0.9))), NE - min(NE, N_TRAIN_EP if SCL == 1.0 else max(1, int(NE * 0.9))), time.time() - t1), flush=True)
N_TRAIN_EP_EFF = min(NE, N_TRAIN_EP if SCL == 1.0 else max(1, int(NE * 0.9)))

def kd_loss_ring(o_s, o_t, a):
    """Locked distil() kd_loss formula on a [..,E,2] ring batch (weight = arrival a)."""
    w = a.unsqueeze(-1)
    return (w * ((o_s[..., :1] - o_t[..., :1]) ** 2 + o_t[..., :1] * (o_s[..., 1:] - o_t[..., 1:]) ** 2)).mean()

def sample_batch(rng_s, n_ep_max):
    """JWIN windows of HWIN consecutive kept steps from the train episodes -> [B,H,E,...]."""
    xs, qs, os_, ls, rs = [], [], [], [], []
    for _ in range(JWIN):
        e = int(rng_s.integers(0, n_ep_max)); s0 = int(rng_s.integers(0, NS_ - HWIN + 1))
        sl = slice(s0, s0 + HWIN)
        xs.append(Xb_all[e, sl]); qs.append(Qb_all[e, sl]); os_.append(O_all[e, sl]); ls.append(L_all[e, sl]); rs.append(R_all[e, sl])
    f = lambda z: torch.cat(z).reshape(-1, HWIN, E, *z[0].shape[3:])
    return f(xs), f(qs), f(os_), f(ls), f(rs)

# teacher flow matrix per batch, built directly from buffer (l_t, r_t) with the SAME
# diagonal / left / right indexing as ring_flows; buffer tensors are already detached.
def teacher_flows(a, l_t, r_t):
    keep = a - l_t - r_t
    V = a.shape[-1]
    F = torch.zeros(*a.shape[:-1], V, V, dtype=a.dtype, device=a.device)
    idx = torch.arange(V, device=a.device)
    F[..., idx, idx] = keep
    F[..., idx, torch.as_tensor(L, device=a.device)] = l_t
    F[..., idx, torch.as_tensor(Rt, device=a.device)] = r_t
    return F

def distil_arm(name, alpha, fw, qw, iters):
    torch.manual_seed(20261223)                       # identical init across arms
    net = Net((24, 24))
    rng_s = np.random.default_rng(20261223)           # identical minibatch windows across arms
    op = torch.optim.Adam(net.parameters(), 2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, iters)
    curve = []
    for it in range(iters):
        X, qb, O_t, l_t, r_t = sample_batch(rng_s, N_TRAIN_EP_EFF)
        a = X[..., 0]
        o = net(X)                                     # [B,H,E,2]
        kd = kd_loss_ring(o, O_t, a)
        if fw == 0.0 and qw == 0.0:
            loss, terms = kd, dict(kd_loss=float(kd), flow_term=0.0, queue_term=0.0, total=float(kd))
        else:
            F_s, l_s, r_s, keep_s = ring_flows(a, o, L, Rt)
            F_t = teacher_flows(a, l_t, r_t)           # detached buffer tensors
            q_after = ring_step_queue(keep_s, l_s, r_s, qb, L, Rt)   # differentiable, student-side
            loss, terms = congestion_distillation_loss(kd, F_s, F_t, qb, q_after, QLIMIT,
                                                       alpha=alpha, flow_weight=fw, queue_weight=qw)
        op.zero_grad(); loss.backward(); op.step(); sch.step()
        if it % max(1, iters // 10) == 0:
            curve.append(dict(it=it, **terms)); print("  %s it %d %s" % (name, it, terms), flush=True)
    return net, curve

# ---------------- 3. train the arms ----------------
t2 = time.time()
ITERS = int(round(6000 * SCL))
ARMS_SPEC = [("baseline_kd", 1.0, 0.0, 0.0), ("cong_flow_only", 1.0, 1.0, 0.0),
             ("cong_queue_only", 0.0, 0.0, 1.0), ("cong_full", 1.0, 1.0, 1.0)]
STUD, CURVES, GAP = {}, {}, {}
for nm, al, fw, qw in ARMS_SPEC:
    net, curve = distil_arm(nm, al, fw, qw, ITERS)
    STUD[nm], CURVES[nm] = net, curve
    with torch.no_grad():   # held-out teacher-student gap (episodes >= N_TRAIN_EP_EFF)
        rng_g = np.random.default_rng(777)
        kds, mses = [], []
        for _ in range(64 if SCL == 1.0 else 8):
            e = int(rng_g.integers(N_TRAIN_EP_EFF, NE)); s0 = int(rng_g.integers(0, NS_ - HWIN + 1))
            sl = slice(s0, s0 + HWIN)
            Xh = Xb_all[e, sl].reshape(-1, HWIN, E, 11); Oh = O_all[e, sl].reshape(-1, HWIN, E, 2)
            ah = Xh[..., 0]
            o = STUD[nm](Xh)
            kds.append(float(kd_loss_ring(o, Oh, ah))); mses.append(float(((o - Oh) ** 2).mean()))
        GAP[nm] = dict(heldout_kd_loss=float(np.mean(kds)), heldout_flow_mse=float(np.mean(mses)))
    print("%s done, heldout gap %s (%.0fs elapsed)" % (nm, GAP[nm], time.time() - t2), flush=True)

torch.save({nm: net.state_dict() for nm, net in STUD.items()}, "%s/students_s%d.pt" % (args.out, SEED))

# ---------------- 4. evaluation (mec_fix.py eval recipe; run_ops verbatim above) ----------------
res, eval_arms = [], {}
res_meta = dict(seed=SEED, mu=MU, queue_limit_slots=QLIMIT, queue_limit_minutes=QLIMIT * 10.0,
                buffer=dict(episodes=NE, kept_steps=NS_, rings=NR, train_episodes=N_TRAIN_EP_EFF,
                            heldout_episodes=NE - N_TRAIN_EP_EFF, window=HWIN, windows_per_batch=JWIN),
                distil_iters=ITERS, heldout_gap=GAP, curves=CURVES,
                teacher_val_total=float(V_["total"]), stage_sha=dict(
                    mec="af6a388f67f3837fd393d6b89717310b1c16862fc33046e90664ab83a656f27e",
                    mec_fix="abefae8905cb4f4cc7fe171d7fb6b7aa79da99da6bd6d09cd435e50e8ff78fa5",
                    edge_ckd="779894d2a6a5d20e263726ede026932e0a90419ff26940a18766d7d6688c6b52",
                    strong_rule="3bccb3f7f02e9dd8c1d103b1224de1e748424a1cc0465d71b96a727a66751bcf",
                    milan_sites_npz="cd853a8269ba0693d52555650775c151ddd58844172b1ac07aeda83baac9022a"))

for sc in ([1.6] if SCL < 1.0 else LOADS):
    EDAYS = 2 if SCL < 1.0 else 20
    gi = int(run(DN * sc, 35, 7, RULE(CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); A = B * sc
    tune = run(A, 35, 7, RULE(CT[:, None, :]), len(cand)).mean(-1).argmax(0)
    rg = run_ops(A, 42, EDAYS, RULE(CT[gi].view(1, 1, 5))); rp = run_ops(A, 42, EDAYS, RULE(CT[tune][None]))
    ref = rg if rg["util"].mean() >= rp["util"].mean() else rp
    arms = {"rule": ref}
    for k in ("kd_total", "kd_own", "direct_total"):
        arms[k + "_locked"] = run_ops(A, 42, EDAYS, NETP(P[k]))
    for nm, net in STUD.items():
        arms[nm] = run_ops(A, 42, EDAYS, NETP(net))
    for k, o in arms.items():
        d = o["util"] - ref["util"]
        # run_ops returns backlog/p95 ALREADY IN MINUTES (Q = slots*10 inside run_ops); slots = /10
        rec = dict(load=sc, mu=MU, arm=k, dutil_mean=float(d.mean()), harmed=int((d < -.002).sum()),
                   worst=float(d.min()), util_mean=float(o["util"].mean()),
                   backlog_mean_slots=float(o["backlog"].mean() / 10), backlog_mean_minutes=float(o["backlog"].mean()),
                   p95_site_mean_slots=float(o["p95"].mean() / 10), p95_site_mean_minutes=float(o["p95"].mean()),
                   p95_worst_site_slots=float(o["p95"].max() / 10), p95_worst_site_minutes=float(o["p95"].max() * 1.0),
                   fwd=float(o["fwd"].mean()), node=d.tolist())
        res.append(rec)
        print("s%d load %.1f %-18s dutil %+.4f harmed %4d worst %+.3f | backlog %.2f min, p95 site %.2f min, worst-site p95 %.2f, fwd %.3f" % (
            SEED, sc, k, d.mean(), (d < -.002).sum(), d.min(), o["backlog"].mean(), o["p95"].mean(), o["p95"].max(), o["fwd"].mean()), flush=True)

res_meta["results"] = res
res_meta["wall_seconds"] = round(time.time() - t0, 1)
json.dump(res_meta, open(OUTJ, "w"))
print("WROTE %s (%.0fs total)" % (OUTJ, time.time() - t0), flush=True)
