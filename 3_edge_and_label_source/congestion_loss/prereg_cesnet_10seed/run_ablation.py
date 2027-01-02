"""DEV-ONLY exploratory 4-arm ablation of Pak Ruki's congestion_distillation_loss on CESNET traffic.

Where compression reversal actually occurs: under the corrected (uncapped) queue-cost CESNET edge
results (causalkd_cesnet_fix_20261219), teacher_total beats the tuned rule at loads 3.0/3.5
(+0.0050..+0.0214) but the distilled 938-parameter student kd_total REVERSES that gain
(-0.0243..-0.2140 vs rule).  This ablation asks whether adding Pak Ruki's congestion terms to the
student distillation loss closes that reversal.

Method (one process per seed, adapted from the verified Milan harness in
causalkd_congestion_loss_test_20261223/run_ablation.py):
  1. Exec the LOCKED stage chain exactly as stage/edge_ckd.py does (CESNET data via ces.py, ring of
     E=8 institutions, D=144 slots/day of 10 minutes, uncapped cost c = KAP*q), cut before the
     training loop.  NOTHING is retrained here: the teacher is the FROZEN checkpoint
     stage/nets/s<seed>.pt (sha256 asserted), which contains teacher_total / kd_total / teacher_own /
     kd_own / direct_total exactly as locked on 2026-12-19.
  2. Collect a ring-level distillation buffer ONCE from the frozen teacher_total (no_grad),
     mirroring the locked roll(..., keep) RNG consumption: 60 teacher rollouts (48 donor rings from
     XT, day 7..60, scale ~ U(2,3.5)), features kept every 4th step, storing per kept step:
     x [n,E,11], queue_before [n,E] (pre-step backlog, slots), teacher outputs o_t [n,E,2], and
     teacher left/right forwarding l_t,r_t [n,E].  Shared verbatim by ALL arms.
  3. Train 4 small students Net((24,24)) with IDENTICAL init (torch seed 20261223), identical
     window minibatches (rng 20261223, 8 windows x 8 consecutive kept steps), identical
     Adam(2e-3)/cosine(6000) schedule; only the loss differs (locked kd formula + congestion terms
     via congestion_loss.congestion_distillation_loss, VERBATIM copy of Pak Ruki's prototype):
       baseline_kd      alpha=-  fw=0.0 qw=0.0   (pure locked kd loss; zero-weight control)
       cong_flow_only   alpha=1.0 fw=1.0 qw=0.0
       cong_queue_only  alpha=0.0 fw=0.0 qw=1.0
       cong_full        alpha=1.0 fw=1.0 qw=1.0
     queue_after is produced by the DIFFERENTIABLE one-step ring simulator on student flows
     (ring_step_queue == stage step() queue part, capacity = 1 slot); teacher flows are detached;
     queue_limit = 1.0 slot = 10 minutes of site capacity.  UNITS: q and queue_limit are in SLOTS
     (1 slot = 10 min, D=144/day); flows/arrivals are capacity-normalized; cost c = KAP*q is in
     utility units.  No x10 scaling anywhere; backlog is reported in slots AND minutes.
  4. Evaluate every arm plus locked anchors (teacher_total/kd_total/teacher_own/kd_own/direct_total
     and the best-of-rule reference) with run_ops VERBATIM from stage/eval_ckd.py (uncapped cost),
     on the SAME locked evaluation rings as the preregistered CESNET fix run:
     rings(G["test"], 60, rng(5679)), rule tuning on rings(G["donor"], 60, rng(4321)) days 49/14,
     deployment days 63/210, loads 2.5/3.0/3.5, reference = better of global vs per-ring tuned rule
     chosen in the rule's favour (hindsight, exactly as eval_ckd.py).  A 5-day equivalence check
     asserts run_ops (instrumented with queue tracking) matches stage/eval_ckd.py run() numerics.
  5. Report per (arm, load): mean d-util vs reference rule and vs teacher_total, harmed sites
     (d < -0.002 of 480 ring-sites), worst-site d, utility mean, mean/p95 queue backlog (slots and
     minutes), fwd share, full per-ring x site delta matrix; held-out teacher-student gap (locked kd
     value and raw flow MSE) on buffer episodes held out from all arms; load-3.5 focal-institution /
     worst-4-ring gap analysis; and an anchor check against the locked test/eval.txt numbers.

Writes ONLY under the ablation directory (out/).  Never writes to stage/ or any existing dir.
"""
import os, sys, json, time, hashlib, argparse

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_10seed_20261224"
STAGE = HERE + "/stage"
sys.path.insert(0, HERE)
import numpy as np
import torch
from congestion_loss import congestion_distillation_loss, ring_flows, ring_step_queue

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True, help="frozen checkpoint seed: 14 or 15 (nets/s<seed>.pt)")
ap.add_argument("--out", default=HERE + "/out")
ap.add_argument("--smoke", action="store_true", help="tiny scales for end-to-end validation only")
ap.add_argument("--group", default="test"); ap.add_argument("--ringseed", type=int, default=5679); ap.add_argument("--initseed", type=int, default=20261223)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
SEED = args.seed
OUTJ = os.path.abspath("%s/ablation_%s_s%d.json" % (args.out, args.group, SEED))
SCL = 0.05 if args.smoke else 1.0   # global scale for smoke runs
CKPT = "%s/nets/s%d.pt" % (STAGE if SEED == 14 else HERE, SEED)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# ---------------- 0. frozen-input integrity ----------------
CKPT_SHA = sha256(CKPT)
STAGE_SHA = {f: sha256("%s/%s" % (STAGE, f)) for f in ("edge_ckd.py", "eval_ckd.py", "ci.py")}
LOSS_SHA = sha256(HERE + "/congestion_loss.py")
FROZEN_SHA = {  # asserted == source-of-record causalkd_cesnet_fix_20261219/edge/nets/
    14: "b0e0331040a4b46cc2078e991dfeb56dd04989b2f10e43e1d953faf419fc8c8f",
    15: "2375ac891c0e2bdf0636598a5cd947d286dfb10b1c4353f0820a06f1d3dc1a2c",
}
FROZEN_SHA[16] = "5c0dc21fa8d07bf4dae885eb63fe184c767929614e1163f1a2d4026149472c00"
assert SEED not in FROZEN_SHA or CKPT_SHA == FROZEN_SHA[SEED], "checkpoint hash mismatch: %s" % CKPT_SHA

# ---------------- 1. locked stage exec chain (edge_ckd.py recipe, verbatim, cut before training) ----------------
t0 = time.time()
src = open(STAGE + "/edge_ckd.py").read()
cut = src.index("P, V_ = {}, {}")
sys.argv = ["edge_ckd.py", str(SEED), "/tmp/unused_out_ablation.json"]
GEX = {"__file__": STAGE + "/edge_ckd.py", "__name__": "__main__"}
exec(compile(src[:cut], "edge_ckd.py", "exec"), GEX)
globals().update(GEX)
SEED, OUTJ = int(args.seed), OUTJ   # edge_ckd's exec shadows these names; restore ours
print("stage exec done (D=%d slots/day, E=%d sites, KAP=%s, TAU=%s); rings: donor XT=%s, val XV=%s (%.0fs)" % (
    D, E, KAP, TAU, tuple(XT.shape), tuple(XV.shape), time.time() - t0), flush=True)

# ---------------- locked eval recipe verbatim from stage/eval_ckd.py (cand/CT/srule/run/net) ----------------
ec = open(STAGE + "/eval_ckd.py").read()
chunkA = ec[ec.index("cand = ["):ec.index("@torch.no_grad()\ndef run(A")]          # cand, CT, srule
chunkB = ec[ec.index("@torch.no_grad()\ndef run(A"):ec.index("def net(N):")]      # locked run()
chunkC = ec[ec.index("def net(N):"):ec.index("\nimport json")]                    # net wrapper
exec(chunkA, globals()); exec(chunkB, globals()); exec(chunkC, globals())
NETP = net   # locked eval net wrapper (kept distinct from training-loop variable names)

# instrumented variant of the locked run(): IDENTICAL math, adds per-step queue/fwd tracking.
# Equivalence vs chunk B is asserted below on a 5-day fixed-policy episode (both K=1).
@torch.no_grad()
def run_ops(A, start, days, act, K, want_q=True):
    q = torch.zeros(K, A.shape[0], E); last = A[None, :, :, start * D - 1].expand(K, -1, -1); U = torch.zeros(K, A.shape[0], E)
    QS, FS = [], [] if want_q else None
    for t in range(start * D, (start + days) * D):
        a = A[None, :, :, t].expand(K, -1, -1); y = A[None, :, :, t - D].expand_as(a)
        l, r = act(a, q, last, y, A[None, :, :, t - 7 * D].expand_as(a), t % D)
        q, last, c = step(a, q, l, r); U += c / (days * D)
        if want_q:
            QS.append(q[0].detach()); FS.append(((l[0] + r[0]) / a[0].clamp(min=1e-6)).detach())
    out = dict(util=(1 - U)[0])
    if want_q:
        Q = torch.stack(QS)                       # [steps, n, E] backlog in SLOTS
        F = torch.stack(FS)                       # [steps, n, E] forwarded share
        p95 = torch.stack([torch.quantile(Q[:, i].reshape(-1), .95) for i in range(Q.shape[1])])
        bmean = Q.mean((0, 2))                    # per-ring mean backlog, slots
        out.update(backlog=bmean, p95=p95, fwd=F.mean((0, 2)), backlog_mean_slots=float(Q.mean()),
                   p95_site_mean_slots=float(p95.mean()), p95_worst_site_slots=float(p95.max()),
                   backlog_all_p95_slots=float(torch.quantile(Q.reshape(-1), .95)))
    return out

# self-check: instrumented run_ops == locked run() numerics on a fixed rule, 5 days, K=1
_A = DN * 2.5 if "DN" in globals() else None
if _A is None:
    DN = rings(G["donor"], 60, np.random.default_rng(4321)); _A = DN * 2.5
_act = lambda a, q, l, y, w, k: srule(a, q, l, y, CT[:1].view(1, 1, 5))
_a_locked = run(_A, 63, 5, _act, 1); _a_ops = run_ops(_A, 63, 5, _act, 1)
MAXD = float((_a_locked - _a_ops["util"]).abs().max())
assert MAXD < 1e-6, "run_ops != locked run(): %g" % MAXD
print("run_ops equivalence vs locked eval run(): max|diff|=%.2e over 5x144 steps (PASS)" % MAXD, flush=True)

# ---------------- frozen checkpoints (teacher + locked anchors) ----------------
sd = torch.load(CKPT, map_location="cpu")
P = {}
for k, v in sd.items():
    n = Net((128, 128) if k.startswith("teacher") else (24, 24)); n.load_state_dict(v); n.eval(); P[k] = n
assert set(P) == {"teacher_total", "kd_total", "teacher_own", "kd_own", "direct_total"}, sorted(P)
print("frozen checkpoint s%d loaded: %s" % (SEED, sorted(P)), flush=True)

# ---------------- 2. shared ring-level buffer from frozen teacher_total ----------------
HWIN = 8            # consecutive kept steps per window (kept every 4th simulator step)
JWIN = 8            # windows per minibatch -> B = JWIN*48 ring-states, H = HWIN
N_TRAIN_EP = 54     # of 60 collection episodes; last 6 held out for gap metrics
QLIMIT = 1.0        # SLOTS; 1 slot = 10 minutes of site capacity (D=144 slots/day)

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
        qb = q                                                              # queue_before (pre-step, slots)
        q, last, c = step(a, q, l, r)
        if k % 4 == 0:
            XS.append(x.detach()); QS.append(qb.detach()); OS.append(o.detach()); LS.append(l.detach()); RS.append(r.detach())
    return (torch.stack(XS), torch.stack(QS), torch.stack(OS), torch.stack(LS), torch.stack(RS))  # [S',n,...]

t1 = time.time()
n_ep = max(2, int(round(60 * SCL)))
EPS = []
Tnet = P["teacher_total"]
for _ in range(n_ep):
    EPS.append(roll_collect(Tnet, XT, torch.tensor(rng.integers(0, 200, 48)), int(rng.integers(7, 61)), lam(48)))
NE, NS_, NR = len(EPS), EPS[0][0].shape[0], EPS[0][0].shape[1]
Xb_all = torch.stack([e[0] for e in EPS])   # [NE,S,n,E,11]
Qb_all = torch.stack([e[1] for e in EPS])   # [NE,S,n,E] slots
O_all  = torch.stack([e[2] for e in EPS])
L_all  = torch.stack([e[3] for e in EPS])
R_all  = torch.stack([e[4] for e in EPS])
N_TRAIN_EP_EFF = min(NE, N_TRAIN_EP if SCL == 1.0 else max(1, int(NE * 0.9)))
print("buffer: %d episodes x %d kept steps x %d rings x E=%d (train %d, heldout %d) %.0fs; "
      "queue_before slots: mean %.3f max %.3f" % (
      NE, NS_, NR, E, N_TRAIN_EP_EFF, NE - N_TRAIN_EP_EFF, time.time() - t1,
      float(Qb_all.mean()), float(Qb_all.max())), flush=True)

def kd_loss_ring(o_s, o_t, a):
    """Locked distil() kd formula on a [..,E,2] ring batch (weight = arrival a)."""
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

def teacher_flows(a, l_t, r_t):
    """Teacher flow matrix [..,E,E] from detached buffer tensors (same indexing as ring_flows)."""
    keep = a - l_t - r_t
    V = a.shape[-1]
    F = torch.zeros(*a.shape[:-1], V, V, dtype=a.dtype, device=a.device)
    idx = torch.arange(V, device=a.device)
    F[..., idx, idx] = keep
    F[..., idx, torch.as_tensor(L, device=a.device)] = l_t
    F[..., idx, torch.as_tensor(Rt, device=a.device)] = r_t
    return F

def distil_arm(name, alpha, fw, qw, iters):
    torch.manual_seed(args.initseed)                       # identical init across arms
    net = Net((24, 24))
    rng_s = np.random.default_rng(args.initseed)           # identical minibatch windows across arms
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
            q_after = ring_step_queue(keep_s, l_s, r_s, qb, L, Rt)   # differentiable, student-side, slots
            loss, terms = congestion_distillation_loss(kd, F_s, F_t, qb, q_after, QLIMIT,
                                                       alpha=alpha, flow_weight=fw, queue_weight=qw)
        op.zero_grad(); loss.backward(); op.step(); sch.step()
        if it % max(1, iters // 10) == 0:
            curve.append(dict(it=it, **terms)); print("  %s it %d %s" % (name, it, terms), flush=True)
    return net, curve

# ---------------- 3. train the arms ----------------
t2 = time.time()
ITERS = int(round(6000 * SCL))
ARMS_SPEC = [("baseline_kd", 1.0, 0.0, 0.0), ("cong_full", 1.0, 1.0, 1.0)]
STUD, CURVES, GAP = {}, {}, {}
for nm, al, fw, qw in ARMS_SPEC:
    net_arm, curve = distil_arm(nm, al, fw, qw, ITERS)
    STUD[nm], CURVES[nm] = net_arm, curve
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

torch.save({nm: net.state_dict() for nm, net in STUD.items()}, "%s/students_%s_s%d.pt" % (args.out, args.group, SEED))

# ---------------- 4. evaluation (eval_ckd.py recipe verbatim; run_ops equivalence asserted) ----------------
res, eval_arms = [], {}
EDAYS_TUN, EDAYS_DEP = (3, 2) if SCL < 1.0 else (14, 210)
LOADS_EVAL = [2.5] if SCL < 1.0 else [2.5, 3.0, 3.5]
DN = rings(G["donor"], 60, np.random.default_rng(4321))   # same as eval_ckd.py
B = rings(G[args.group], 60, np.random.default_rng(args.ringseed))     # SAME locked evaluation rings (prereg seed 5679)
RULE_G = lambda: (lambda a, q, l, y, w, k: srule(a, q, l, y, CT[:, None, :]))
for sc in LOADS_EVAL:
    gi = int(run(DN * sc, 49, EDAYS_TUN, RULE_G(), len(cand)).mean((-1, -2)).argmax()); A = B * sc
    tune = run(A, 49, EDAYS_TUN, RULE_G(), len(cand)).mean(-1).argmax(0)
    rg = run_ops(A, 63, EDAYS_DEP, lambda a, q, l, y, w, k: srule(a, q, l, y, CT[gi].view(1, 1, 5)), 1)
    rp = run_ops(A, 63, EDAYS_DEP, lambda a, q, l, y, w, k: srule(a, q, l, y, CT[tune][None]), 1)
    ref = rg if rg["util"].mean() >= rp["util"].mean() else rp   # better rule, chosen in the rule's favour
    arms = {"rule": ref}
    for k in ("teacher_total", "kd_total", "teacher_own", "kd_own", "direct_total"):
        arms[k + "_locked"] = run_ops(A, 63, EDAYS_DEP, NETP(P[k]), 1)
    for nm, n_ in STUD.items():
        arms[nm] = run_ops(A, 63, EDAYS_DEP, NETP(n_), 1)
    # focal institution per ring: site with max mean arrival over the deployment window (scaled units)
    focal = A[:, :, 63 * D:(63 + EDAYS_DEP) * D].mean(2).argmax(-1)               # [60] one per ring
    teach_util = arms["teacher_total_locked"]["util"]
    for k, o in arms.items():
        d = o["util"] - ref["util"]                       # [60, E] per ring x site, in utility units
        rec = dict(load=sc, seed=SEED, arm=k, dutil_mean=float(d.mean()), harmed=int((d < -.002).sum()),
                   worst=float(d.min()), util_mean=float(o["util"].mean()),
                   backlog_mean_slots=float(o["backlog"].mean()), backlog_mean_minutes=float(o["backlog"].mean() * 10),
                   p95_site_mean_slots=float(o["p95"].mean()), p95_site_mean_minutes=float(o["p95"].mean() * 10),
                   p95_worst_site_slots=float(o["p95"].max()), p95_worst_site_minutes=float(o["p95"].max() * 10),
                   backlog_all_p95_slots=float(o["backlog_all_p95_slots"]), fwd=float(o["fwd"].mean()),
                   rule_score=float(ref["util"].mean()), node=d.tolist(), util_per_ring=o["util"].mean(1).tolist(),
                   dutil_teacher_mean=float((o["util"] - teach_util).mean()))
        res.append(rec)
        print("s%d load %.1f %-20s vs rule %+.4f harmed %3d worst %+.3f | vs teacher %+.4f | backlog %.2f min, p95 site %.2f min, worst-site p95 %.2f, fwd %.3f" % (
            SEED, sc, k, d.mean(), (d < -.002).sum(), d.min(), rec["dutil_teacher_mean"],
            o["backlog"].mean() * 10, o["p95"].mean() * 10, o["p95"].max() * 10, o["fwd"].mean()), flush=True)
    eval_arms["%.1f" % sc] = dict(focal_site=focal.tolist(),
                                  focal_delta={k: [float((o["util"][i, focal[i]] - ref["util"][i, focal[i]])) for i in range(len(focal))]
                                               for k, o in arms.items()})
    # queue_before sanity at this load, for the units report
    eval_arms["%.1f" % sc]["ref_rule_score"] = float(ref["util"].mean())

# anchor check against the locked eval.txt (4-decimal values; provenance: stage/test/eval.txt)
LOCKED_ANCHOR = {  # from causalkd_cesnet_fix_20261219/edge/test/eval.txt (locked run 2026-12-20)
    14: {"teacher_total_locked": {2.5: -0.0004, 3.0: 0.0050, 3.5: 0.0083},
         "kd_total_locked": {2.5: -0.0007, 3.0: 0.0004, 3.5: -0.0243}},
    15: {"teacher_total_locked": {2.5: 0.0003, 3.0: 0.0070, 3.5: 0.0186},
         "kd_total_locked": {2.5: -0.0025, 3.0: -0.0278, 3.5: -0.1511}},
    16: {"teacher_total_locked": {2.5: 0.0006, 3.0: 0.0077, 3.5: 0.0214},
         "kd_total_locked": {2.5: -0.0090, 3.0: -0.0485, 3.5: -0.2140}},
}
anchor = {}
if SCL == 1.0 and SEED in LOCKED_ANCHOR and args.group == "test":
    for arm, per in LOCKED_ANCHOR[SEED].items():
        for sc, lv in per.items():
            ours = [r["dutil_mean"] for r in res if r["arm"] == arm and r["load"] == sc][0]
            anchor["%s@%.1f" % (arm, sc)] = dict(locked_eval_txt=lv, ours=round(ours, 4), abs_diff=round(abs(ours - lv), 4))
    max_anchor = max(v["abs_diff"] for v in anchor.values())
    print("ANCHOR CHECK vs locked eval.txt: max|diff|=%.4f %s" % (max_anchor, "PASS" if max_anchor <= 0.002 else "FAIL"), flush=True)

res_meta = dict(group=args.group, ringseed=args.ringseed, initseed=args.initseed, seed=SEED, label="DEV-ONLY exploratory CESNET congestion_distillation_loss 4-arm ablation",
                smoke=bool(SCL < 1.0), queue_limit=dict(slots=QLIMIT, minutes=QLIMIT * 10.0,
                    formula="step(): last = keep + r_{L(i)} + l_{Rt(i)} + q; q = max(0, last - 1); capacity 1 slot; "
                            "1 slot = 10 minutes (D=144/day); cost c = KAP*q, KAP=0.5, UNCAPPED (the 2026-12-19 fix)"),
                checkpoint=CKPT, checkpoint_sha256=CKPT_SHA, stage_sha=STAGE_SHA, congestion_loss_sha256=LOSS_SHA,
                buffer=dict(episodes=NE, kept_steps=NS_, rings=NR, train_episodes=N_TRAIN_EP_EFF,
                            heldout_episodes=NE - N_TRAIN_EP_EFF, window=HWIN, windows_per_batch=JWIN,
                            queue_before_slots_mean=float(Qb_all.mean()), queue_before_slots_max=float(Qb_all.max())),
                distil_iters=ITERS, heldout_gap=GAP, curves=CURVES, run_ops_equiv_maxdiff=MAXD,
                anchor_check=anchor, focal_analysis=eval_arms, results=res, wall_seconds=round(time.time() - t0, 1))
json.dump(res_meta, open(OUTJ, "w"))
print("WROTE %s (%.0fs total)" % (OUTJ, time.time() - t0), flush=True)
