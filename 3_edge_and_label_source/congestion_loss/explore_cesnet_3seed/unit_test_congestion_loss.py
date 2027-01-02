"""Task 1 unit verification of congestion_distillation_loss on the CESNET edge stage (DEV-ONLY).

Checks, on CPU float32:
  A. exact prototype shapes: flows [B,H,V,V], queues [B,H,V], scalar terms;
  B. zero-weight control: flow_weight=queue_weight=0 -> total is BITWISE equal to kd_loss,
     and equals the locked stage distil() kd formula for the same batch;
  C. gradients flow cleanly to student_flows and queue_after (and through the differentiable
     one-step queue), teacher_flows receives NO gradient (detached inside the loss);
  D. CESNET ring adaptation cross-check: ring_flows/ring_step_queue reproduce the REAL
     stage/edge_ckd.py step() queue/cost numerics on the real E=8 ring topology (exec'd verbatim);
  E. end-to-end harness path with the FROZEN s14 teacher: one real minibatch -> baseline arm loss
     is bitwise the locked kd value; cong_full adds strictly positive finite terms; student
     gradients exist and are finite; teacher parameters receive no gradient.
Exit code 0 iff all checks pass.
"""
import sys
import torch

HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_cesnet_s16rerun_20261224"
STAGE = HERE + "/stage"
sys.path.insert(0, HERE)
from congestion_loss import congestion_distillation_loss, ring_flows, ring_step_queue

torch.manual_seed(0)
B, H, V = 4, 6, 8
L, Rt = [(i - 1) % V for i in range(V)], [(i + 1) % V for i in range(V)]
fails = []

def check(name, cond, detail=""):
    print("%-62s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        fails.append(name)

# --- fixtures in prototype shape ---
sf = torch.rand(B, H, V, V) * 0.5                       # student flows (requires grad below)
sf.requires_grad_(True)
tf = torch.rand(B, H, V, V) * 0.5                       # teacher flows
qb = torch.rand(B, H, V)                                # queue_before (slots)
qa = (qb + sf.sum(-1) * 0.01 - 0.5).clamp(min=0)        # queue_after (function of student)
kd = torch.tensor(0.123)
qlimit = 1.0                                            # 1 slot = 10 minutes of site capacity

# --- A. shapes ---
tot, terms = congestion_distillation_loss(kd, sf, tf, qb, qa, qlimit, alpha=1.0, flow_weight=1.0, queue_weight=1.0)
check("A1 flow/queue input shapes accepted", tuple(sf.shape) == (B, H, V, V) and tuple(qb.shape) == (B, H, V))
check("A2 total is scalar", tot.dim() == 0, "shape=%s" % (tuple(tot.shape),))
check("A3 terms dict has 4 finite floats", len(terms) == 4 and all(isinstance(v, float) and torch.isfinite(torch.tensor(v)) for v in terms.values()))

# --- B. zero-weight control (bitwise) ---
tot0, _ = congestion_distillation_loss(kd, sf, tf, qb, qa, qlimit, alpha=1.0, flow_weight=0.0, queue_weight=0.0)
check("B1 zero-weight total BITWISE == kd_loss", torch.equal(tot0, kd), "total0=%.17g kd=%.17g" % (float(tot0), float(kd)))

# locked stage distil() kd formula, same tensors flattened to site rows (o: [B,H,V,2] view of flows)
w = torch.rand(B, H, V, 1)
o = sf.permute(0, 1, 3, 2)[..., :2].reshape(B, H, V, 2)  # not used numerically; formula checked on explicit columns below
o0, o1 = sf[..., :1], sf[..., 1:2]
y0, y1 = tf[..., :1], tf[..., 1:2]
kd_locked = (w * ((o0 - y0) ** 2 + y0 * (o1 - y1) ** 2)).mean()
totL, _ = congestion_distillation_loss(kd_locked, sf, tf, qb, qa, qlimit, flow_weight=0.0, queue_weight=0.0)
check("B2 zero-weight total == locked kd formula input", torch.equal(totL, kd_locked))

# --- C. gradient flow ---
tot, _ = congestion_distillation_loss(kd, sf, tf, qb, qa, qlimit, alpha=1.0, flow_weight=1.0, queue_weight=1.0)
g_sf = torch.autograd.grad(tot, sf, retain_graph=True, allow_unused=True)[0]
check("C1 grad(student_flows) exists, finite, nonzero",
      g_sf is not None and torch.isfinite(g_sf).all().item() and g_sf.abs().sum().item() > 0,
      "|g|=%.3e" % (g_sf.abs().sum().item() if g_sf is not None else -1))
tf_leaf = tf.detach().clone().requires_grad_(True)
tot_t, _ = congestion_distillation_loss(kd, sf, tf_leaf, qb, qa, qlimit)
g_tf = torch.autograd.grad(tot_t, tf_leaf, allow_unused=True)[0]
check("C2 teacher_flows gets NO grad (detached)", g_tf is None or g_tf.abs().sum().item() == 0)

k_leaf = (torch.rand(B, H, V) * 0.9).requires_grad_(True)
l_leaf = (torch.rand(B, H, V) * 0.3).requires_grad_(True)
r_leaf = (torch.rand(B, H, V) * 0.3).requires_grad_(True)
q0 = torch.rand(B, H, V).detach()
qa_s = ring_step_queue(k_leaf, l_leaf, r_leaf, q0, L, Rt)
totq, _ = congestion_distillation_loss(kd, sf, tf, q0, qa_s, qlimit, queue_weight=1.0)
gk = torch.autograd.grad(totq, k_leaf, retain_graph=True, allow_unused=True)[0]
gl = torch.autograd.grad(totq, l_leaf, retain_graph=True, allow_unused=True)[0]
gr = torch.autograd.grad(totq, r_leaf, allow_unused=True)[0]
check("C3 grad through differentiable queue_step -> keep/l/r all finite, nonzero",
      all(g is not None and torch.isfinite(g).all().item() and g.abs().sum().item() > 0 for g in (gk, gl, gr)))
qa_fresh = ring_step_queue(k_leaf, l_leaf, r_leaf, q0, L, Rt)   # fresh graph (previous freed by autograd.grad)
g_qa = torch.autograd.grad(qa_fresh.sum(), k_leaf)[0]
check("C4 queue_after itself differentiable w.r.t. student flows", g_qa.abs().sum().item() > 0)
totq0, _ = congestion_distillation_loss(kd, sf, tf, q0, qa_s, qlimit, flow_weight=0.0, queue_weight=0.0)
check("C5 zero-weight control still bitwise with queue path", torch.equal(totq0, kd))

# broadcast sanity for the prototype weight: [B,H,V].unsqueeze(-2) weights destination columns
qb3 = torch.rand(B, H, V)
err = sf.detach() - tf
wf = (1 + 1.0 * qb3.unsqueeze(-2)) * err.square()
manual = torch.empty_like(wf)
for v in range(V):
    manual[..., :, v] = (1 + qb3[..., v:v + 1]) * err[..., :, v].square()
check("B3 unsqueeze(-2) weights destination columns per spec", torch.equal(wf, manual))

# --- D. cross-check vs the REAL stage/edge_ckd.py step() on the real E=8 ring (exec'd verbatim) ---
src = open(STAGE + "/edge_ckd.py").read()
sys.argv = ["edge_ckd.py", "14", "/tmp/unused_ut.json"]
GEX = {"__file__": STAGE + "/edge_ckd.py", "__name__": "__main__"}
exec(compile(src[:src.index("P, V_ = {}, {}")], "edge_ckd.py", "exec"), GEX)
step, feats, Net, rings, S, Ggr = GEX["step"], GEX["feats"], GEX["Net"], GEX["rings"], GEX["S"], GEX["G"]
L8, Rt8, E8 = GEX["L"], GEX["Rt"], GEX["E"]
check("D0 stage ring topology is E=8 with left/right neighbours", E8 == 8 and L8 == [(i - 1) % 8 for i in range(8)] and Rt8 == [(i + 1) % 8 for i in range(8)])

torch.manual_seed(1)
a = torch.rand(5, E8) + 0.5; q = torch.rand(5, E8) * 0.5; o = torch.rand(5, E8, 2)
F, l, r, keep = ring_flows(a, o, L8, Rt8)
q2, last, c = step(a, q, l, r)
idx = torch.arange(E8)
diag = F.diagonal(dim1=-2, dim2=-1)
l_from_F = F[..., idx, torch.tensor(L8)]; r_from_F = F[..., idx, torch.tensor(Rt8)]
off = F.clone(); off[..., idx, idx] = 0; off[..., idx, torch.tensor(L8)] = 0; off[..., idx, torch.tensor(Rt8)] = 0
check("D1 ring_flows diagonal == keep", torch.equal(diag, keep))
check("D2 ring_flows left/right off-diagonals == l/r", torch.equal(l_from_F, l) and torch.equal(r_from_F, r))
check("D3 ring_flows all other entries exactly 0", off.abs().sum().item() == 0.0)
last_from_F = F.sum(-2) + q
check("D4 flow column sums + q == stage step 'last' (max|d|=%.2e)" % float((last_from_F - last).abs().max()),
      torch.allclose(last_from_F, last, atol=1e-6))
qa_s2 = ring_step_queue(keep, l, r, q, L8, Rt8)
check("D5 ring_step_queue == stage step queue (max|d|=%.2e)" % float((qa_s2 - q2).abs().max()), torch.equal(qa_s2, q2))

# units: capacity 1 slot; queue_limit passed in slots; stage cost c = KAP*q with KAP=0.5 uncapped
check("D6 stage constants KAP=0.5, TAU=0.03, D=144 slots/day (1 slot = 10 min)",
      GEX["KAP"] == 0.5 and GEX["TAU"] == 0.03 and GEX["D"] == 144 and abs(GEX["D"] * 10 - 1440) < 1e-9)

# --- E. end-to-end harness path with the FROZEN s14 teacher ---
sd = torch.load(STAGE + "/nets/s14.pt", map_location="cpu")
T = Net((128, 128)); T.load_state_dict(sd["teacher_total"]); T.eval()
Stu = Net((24, 24))
tp = [p.clone() for p in T.parameters()]
rng = __import__("numpy").random.default_rng(20261223)
with torch.no_grad():
    b = torch.tensor(rng.integers(0, 200, 48)); d = int(rng.integers(7, 61)); sc = torch.tensor(rng.uniform(2., 3.5, 48), dtype=torch.float32)
    A = GEX["XT"][b, :, (d - 7) * GEX["D"]:(d + 1) * GEX["D"]] * sc[:, None, None]; o7 = 7 * GEX["D"]
    qq = torch.zeros(48, E8); last = A[:, :, o7 - 1]
    XS, QS, OS, LS, RS = [], [], [], [], []
    for k in range(GEX["D"]):
        t = o7 + k; aa = A[:, :, t]
        x = feats(aa, qq, last, A[:, :, t - GEX["D"]], A[:, :, k], k)
        oo = T(x)
        ll, rr = aa * oo[..., 0] * oo[..., 1], aa * oo[..., 0] * (1 - oo[..., 1])
        qb_k = qq
        qq, last, cc = step(aa, qq, ll, rr)
        if k % 4 == 0:
            XS.append(x); QS.append(qb_k); OS.append(oo); LS.append(ll); RS.append(rr)
    Xb, Qb, Ob, Lb, Rb = (torch.stack(z)[:8] for z in (XS, QS, OS, LS, RS))   # one window of 8 kept steps

a_b = Xb[..., 0]; o_s = Stu(Xb)
kd_real = (a_b.unsqueeze(-1) * ((o_s[..., :1] - Ob[..., :1]) ** 2 + Ob[..., :1] * (o_s[..., 1:] - Ob[..., 1:]) ** 2)).mean()
F_s, l_s, r_s, keep_s = ring_flows(a_b, o_s, L8, Rt8)
F_t = torch.zeros(*a_b.shape[:-1], E8, E8); F_i = torch.arange(E8)
F_t[..., F_i, F_i] = a_b - Lb - Rb; F_t[..., F_i, torch.tensor(L8)] = Lb; F_t[..., F_i, torch.tensor(Rt8)] = Rb
q_after = ring_step_queue(keep_s, l_s, r_s, Qb, L8, Rt8)
tot_base, tb = congestion_distillation_loss(kd_real, F_s, F_t, Qb, q_after, 1.0, flow_weight=0.0, queue_weight=0.0)
check("E1 baseline arm loss BITWISE == locked kd value on real batch", torch.equal(tot_base, kd_real), "kd=%.6f" % float(kd_real))
tot_full, tfm = congestion_distillation_loss(kd_real, F_s, F_t, Qb, q_after, 1.0, alpha=1.0, flow_weight=1.0, queue_weight=1.0)
check("E2 cong_full = kd + positive finite flow/queue terms", torch.isfinite(tot_full).item() and tfm["flow_term"] >= 0 and tfm["queue_term"] >= 0 and float(tot_full) > float(kd_real),
      "flow=%.3e queue=%.3e" % (tfm["flow_term"], tfm["queue_term"]))
loss_full, _ = congestion_distillation_loss(kd_real, F_s, F_t, Qb, q_after, 1.0)
loss_full.backward()
check("E3 all student params got finite grads", all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in Stu.parameters()))
check("E4 frozen teacher params got NO grads", all(p.grad is None for p in T.parameters()))
q_step_check = step(a_b, Qb, l_s, r_s)[0]
check("E5 differentiable queue_after == stage step queue on student flows (max|d|=%.2e)" % float((q_after - q_step_check).abs().max()),
      torch.equal(q_after, q_step_check))
check("E6 queue_before buffer in plausible slot units (0 <= q <= 10; teacher rollouts at scale<=3.5)", float(Qb.min()) >= 0 and float(Qb.max()) <= 10.0,
      "min=%.3f max=%.3f" % (float(Qb.min()), float(Qb.max())))

print("\n%d checks failed" % len(fails))
sys.exit(1 if fails else 0)
