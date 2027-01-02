"""Milan MEC with the CORRECTED cost model (uncapped queue cost), otherwise identical to mec_ops.py.
Fix: the original per-site cost c = min(1, 0.5 q) stops growing once a queue is long, so the ring objective could accept
very long queues at a few sites. Here c = 0.5 q (no cap) for kept and forwarded load, so cost grows with queue delay.
Original note: Milan MEC replication with operational metrics (review items M3/M5). Execs the unchanged mec.py up to its evaluation loop,
so data, split (spatial rings + days 7-33 train / 35-41 rule tuning / 42-61 test), teachers and students are identical.
Adds, per site over the 20 test days: utility change vs the reference rule (as in the paper), mean backlog and 95th-percentile
backlog in minutes of site capacity (backlog q is in units of one 10-minute slot of capacity, so minutes = 10 q), and the share of
offered load forwarded to neighbors (backhaul use).
Run: MU=0|10 LOADS=1.6,1.7,1.8 python3 mec_ops.py SEED test OUT.json"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(HERE + "/mec.py").read()
src = src.replace('HERE = os.path.dirname(os.path.abspath(__file__))', 'HERE = "%s"' % HERE)
FIX = (("c = (KAP * q).clamp(max=1)", "c = KAP * q"), ("(TAU + c[..., L]).clamp(max=1)", "(TAU + c[..., L])"), ("(TAU + c[..., Rt]).clamp(max=1)", "(TAU + c[..., Rt])"))
inj = "MU = float(os.environ.get(\"MU\", \"0\"))"
assert inj in src
src = src.replace(inj, inj + "\nfor _a, _b in %r:\n    assert _a in src, _a; src = src.replace(_a, _b)" % (FIX,))
cut = src.index("for sc in LOADS:")
exec(compile(src[:cut], "mec.py", "exec"))

@torch.no_grad()
def run_ops(A, start, days, act):
    q = torch.zeros(1, A.shape[0], E); last = A[None, :, :, start * D - 1]; U = torch.zeros(1, A.shape[0], E)
    QS, FW, OF = [], torch.zeros(A.shape[0], E), torch.zeros(A.shape[0], E)
    for t in range(start * D, (start + days) * D):
        a = A[None, :, :, t]; l, r = act(a, q, last, A[None, :, :, t - D], A[None, :, :, t - 7 * D], t % D)
        q, last, c = step(a, q, l, r); U += c / (days * D); QS.append(q[0].clone()); FW += (l + r)[0]; OF += a[0]
    Q = torch.stack(QS, -1) * 10.                     # minutes of site capacity
    return dict(util=(1 - U)[0], backlog=Q.mean(-1), p95=torch.quantile(Q, .95, dim=-1), fwd=FW / OF.clamp(min=1e-9))

res = []
tag = "mu%g" % MU
for sc in LOADS:
    gi = int(run(DN * sc, 35, 7, RULE(CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); A = B * sc
    tune = run(A, 35, 7, RULE(CT[:, None, :]), len(cand)).mean(-1).argmax(0)
    rg = run_ops(A, 42, 20, RULE(CT[gi].view(1, 1, 5))); rp = run_ops(A, 42, 20, RULE(CT[tune][None]))
    ref = rg if rg["util"].mean() >= rp["util"].mean() else rp
    arms = {"rule": ref}
    for k in ("kd_total", "kd_own", "direct_total"):
        arms[k] = run_ops(A, 42, 20, NETP(P[k]))
    for k, o in arms.items():
        d = o["util"] - ref["util"]
        res.append(dict(load=sc, mu=MU, policy=k, node=d.tolist(), backlog=o["backlog"].tolist(), p95=o["p95"].tolist(), fwd=o["fwd"].tolist()))
        print("%s load %.1f %-12s dutil %+.4f harmed %4d worst %+.3f | backlog %.2f min, p95 site %.2f min, worst-site p95 %.2f, fwd %.3f" % (
            tag, sc, k, d.mean(), (d < -.002).sum(), d.min(), o["backlog"].mean(), o["p95"].mean(), o["p95"].max(), o["fwd"].mean()), flush=True)
json.dump(res, open(OUTJ, "w"))
