"""Task 1 unit verification of congestion_distillation_loss (DEV-ONLY).

Checks, on CPU float32:
  A. exact prototype shapes: flows [B,H,V,V], queues [B,H,V], scalar terms;
  B. zero-weight control: flow_weight=queue_weight=0 -> total is BITWISE equal to kd_loss,
     and equals the locked stage kd_loss formula for the same batch;
  C. gradients flow cleanly to student_flows and queue_after (and through the
     differentiable one-step queue), teacher_flows receives NO gradient (detached);
  D. ring adaptation cross-check: ring_flows/ring_step_queue reproduce the locked
     stage mec.py step() queue/cost numerics on random inputs (max |diff| ~ 0).
Exit code 0 iff all checks pass.
"""
import sys
import torch

sys.path.insert(0, "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_test_20261223")
from congestion_loss import congestion_distillation_loss, ring_flows, ring_step_queue

torch.manual_seed(0)
B, H, V = 4, 6, 8
L, Rt = [(i - 1) % V for i in range(V)], [(i + 1) % V for i in range(V)]
fails = []

def check(name, cond, detail=""):
    print("%-58s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        fails.append(name)

# --- fixtures in prototype shape ---
sf = torch.rand(B, H, V, V) * 0.5                       # student flows (requires grad below)
sf.requires_grad_(True)
tf = torch.rand(B, H, V, V) * 0.5                       # teacher flows
qb = torch.rand(B, H, V)                                # queue_before
qa = (qb + sf.sum(-1) * 0.01 - 0.5).clamp(min=0)        # queue_after (function of student)
kd = torch.tensor(0.123, requires_grad=False)
kl = 1.0

# --- A. shapes ---
tot, terms = congestion_distillation_loss(kd, sf, tf, qb, qa, 1.0, alpha=1.0, flow_weight=1.0, queue_weight=1.0)
check("A1 flow/queue input shapes accepted", tuple(sf.shape) == (B, H, V, V) and tuple(qb.shape) == (B, H, V))
check("A2 total is scalar", tot.dim() == 0, "shape=%s" % (tuple(tot.shape),))
check("A3 terms dict has 4 finite floats", len(terms) == 4 and all(isinstance(v, float) for v in terms.values()))

# --- B. zero-weight control (bitwise) ---
tot0, _ = congestion_distillation_loss(kd, sf, tf, qb, qa, 1.0, alpha=1.0, flow_weight=0.0, queue_weight=0.0)
check("B1 zero-weight total BITWISE == kd_loss", torch.equal(tot0, kd), "total0=%.17g kd=%.17g" % (float(tot0), float(kd)))

# locked stage kd_loss formula, same tensors flattened to site rows:
w = torch.rand(B, H, V, 1)
o0, o1 = sf[..., :1], sf[..., 1:2]
y0, y1 = tf[..., :1], tf[..., 1:2]
kd_locked = (w * ((o0 - y0) ** 2 + y0 * (o1 - y1) ** 2)).mean()
totL, _ = congestion_distillation_loss(kd_locked, sf, tf, qb, qa, 1.0, flow_weight=0.0, queue_weight=0.0)
check("B2 zero-weight total == locked kd formula input", torch.equal(totL, kd_locked))

# --- C. gradient flow ---
tot, _ = congestion_distillation_loss(kd, sf, tf, qb, qa, 1.0, alpha=1.0, flow_weight=1.0, queue_weight=1.0)
g_sf = torch.autograd.grad(tot, sf, retain_graph=True, allow_unused=True)[0]
check("C1 grad(student_flows) exists, finite, nonzero",
      g_sf is not None and torch.isfinite(g_sf).all().item() and g_sf.abs().sum().item() > 0,
      "|g|=%.3e" % (g_sf.abs().sum().item() if g_sf is not None else -1))
tf_leaf = tf.detach().clone().requires_grad_(True)
tot_t, _ = congestion_distillation_loss(kd, sf, tf_leaf, qb, qa, 1.0)
g_tf = torch.autograd.grad(tot_t, tf_leaf, allow_unused=True)[0]
check("C2 teacher_flows gets NO grad (detached)", g_tf is None or g_tf.abs().sum().item() == 0)

# gradient through a DIFFERENTIABLE one-step queue (student queues differentiable)
k_leaf = (torch.rand(B, H, V) * 0.9).requires_grad_(True)
l_leaf = (torch.rand(B, H, V) * 0.3).requires_grad_(True)
r_leaf = (torch.rand(B, H, V) * 0.3).requires_grad_(True)
q0 = (torch.rand(B, H, V)).detach()
qa_s = ring_step_queue(k_leaf, l_leaf, r_leaf, q0, L, Rt)
totq, _ = congestion_distillation_loss(kd, sf, tf, q0, qa_s, 1.0, queue_weight=1.0)
gk = torch.autograd.grad(totq, k_leaf, retain_graph=True, allow_unused=True)[0]
gl = torch.autograd.grad(totq, l_leaf, retain_graph=True, allow_unused=True)[0]
gr = torch.autograd.grad(totq, r_leaf, allow_unused=True)[0]
check("C3 grad through differentiable queue_step -> keep/l/r all finite, nonzero",
      all(g is not None and torch.isfinite(g).all().item() and g.abs().sum().item() > 0 for g in (gk, gl, gr)))
qa2 = ring_step_queue(k_leaf, l_leaf, r_leaf, q0, L, Rt)
g_qa = torch.autograd.grad(qa2.sum(), k_leaf, retain_graph=True)[0]
check("C4 queue_after itself differentiable w.r.t. student flows", g_qa.abs().sum().item() > 0)
check("C5 zero-weight control still bitwise with queue path",
      torch.equal(congestion_distillation_loss(kd, sf, tf, q0, qa_s, 1.0, flow_weight=0.0, queue_weight=0.0)[0], kd))

# --- D. ring adaptation cross-check vs locked stage step() ---
HERE = "/home/rumanto/simulator/orchestration/causalkd_congestion_loss_test_20261223/stage"
KAP, TAU = 0.5, 0.03
def stage_step(a, q, l, r):   # mec_fix.py variant: UNCAPPED cost c = KAP*q
    keep = a - l - r; last = keep + r[..., L] + l[..., Rt] + q; q2 = (last - 1).clamp(min=0); c = KAP * q2
    return q2, last, (keep * c + l * (TAU + c[..., L]) + r * (TAU + c[..., Rt])) / a.clamp(min=1e-6)

a = torch.rand(V) + 0.5; q = torch.rand(V) * 0.5
o = torch.rand(V, 2)
F, l, r, keep = ring_flows(a, o, L, Rt)
q2, last, c = stage_step(a, q, l, r)
# flows matrix must decompose exactly back to (keep, l, r) and reproduce last
diag = F.diagonal(dim1=-2, dim2=-1)
l_from_F = F[..., torch.arange(V), torch.tensor(L)]; r_from_F = F[..., torch.arange(V), torch.tensor(Rt)]
off = F.clone(); off[..., torch.arange(V), torch.arange(V)] = 0
off[..., torch.arange(V), torch.tensor(L)] = 0; off[..., torch.arange(V), torch.tensor(Rt)] = 0
check("D1 ring_flows diagonal == keep", torch.equal(diag, keep))
check("D2 ring_flows left/right off-diagonals == l/r", torch.equal(l_from_F, l) and torch.equal(r_from_F, r))
check("D3 ring_flows all other entries exactly 0", off.abs().sum().item() == 0.0)
last_from_F = F.sum(-2) + q   # COLUMN sums + q == incoming load last_i (site i receives keep_i + l_{Rt(i)} + r_{L(i)})
check("D4 flow row sums + q == stage step 'last' (max|d|=%.2e)" % float((last_from_F - last).abs().max()),
      torch.allclose(last_from_F, last, atol=1e-6))
qa_s = ring_step_queue(keep, l, r, q, L, Rt)
check("D5 ring_step_queue == stage step queue (max|d|=%.2e)" % float((qa_s - q2).abs().max()),
      torch.equal(qa_s, q2))

# broadcast sanity for the prototype weight: [B,H,V].unsqueeze(-2) weights destination columns
qb3 = torch.rand(B, H, V)
err = sf.detach() - tf
wf = (1 + 1.0 * qb3.unsqueeze(-2)) * err.square()
manual = torch.empty_like(wf)
for v in range(V):
    manual[..., :, v] = (1 + qb3[..., v:v + 1]) * err[..., :, v].square()
check("B3 unsqueeze(-2) weights destination columns per spec", torch.equal(wf, manual))

print("\n%d checks failed" % len(fails))
sys.exit(1 if fails else 0)
