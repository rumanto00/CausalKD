"""K1 in link adaptation: one user's MCS choice changes OTHER users' throughput in a shared cell.
Cell of U users, C transmissions per TTI. HARQ retransmissions are served first (common practice), so every failed
attempt takes a slot another user's new packet would have used. Link law = pinned Sionna SYS TBLER table (linklaw.npz);
MCS locked for retries, Chase combining, at most 3 attempts. SINR per user: AR(1) around a user centre, report = last SINR + 1 dB noise.
Arms, same student (report, centre-free, 1 input -> 25 MCS scores, 2x16 hidden):
 pd   = policy distillation (Khosravi-style): student imitates the own-throughput teacher's chosen MCS
 pd_eff, kd_eff = the same with the own-link efficiency teacher (bits per attempt, Ericsson-style throughput objective)
 kd   = response KD: student matches the teacher's own-response scores (bits delivered per packet)
 ckd  = CausalKD: student matches the teacher's whole-cell response = own bits - lambda * slots used, lambda measured by intervention
 ckd_safeK = CausalKD with a per-user constraint: the teacher also pays K * lambda for every slot beyond what OLLA would use on the same packet
 olla = rule, BLER target 0.1.
Deploy: even users run the student, odd users OLLA; baseline: all OLLA. Report harm to the OLLA users.
Run: python3 cell.py SEED OUT.json [CENTRE_LO CENTRE_HI]"""
import sys, json, numpy as np, torch, torch.nn as nn
seed, out = int(sys.argv[1]), sys.argv[2]; LO, HI = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (6., 26.)
L = np.load("linklaw.npz"); SD, TB, RATE = L["sinr_db"], L["tbler"], L["rate"]; NM = len(RATE); U, C, ATT, PHI = 8, 4, 3, .9
rng = np.random.default_rng(seed); torch.manual_seed(seed)
def tbler(m, s_lin):                              # m: int array, s_lin: combined linear SINR
    i = np.clip(np.round((10 * np.log10(np.maximum(s_lin, 1e-6)) - SD[0]) / .25).astype(int), 0, len(SD) - 1); return TB[m, i]
def packet_outcomes(s0, m, q, Z):                    # paired: same SINR path and quantile for every MCS -> bits, attempts
    s, comb, done, att, bits = s0.copy(), np.zeros_like(s0), np.zeros(s0.shape, bool), np.zeros(s0.shape), np.zeros(s0.shape)
    for t in range(ATT):
        comb = comb + np.where(done, 0, 10 ** (s / 10)); ok = (~done) & (q < 1 - tbler(m, comb)); att += ~done; bits += ok * RATE[m]; done |= ok
        s = s + Z[t] * PHI
    return bits, att
# ---------- teacher data by intervention: all 25 MCS on the same packet
N = 60000; c = rng.uniform(LO, HI, N); s0 = c + rng.normal(0, 3, N); rep = s0 + rng.normal(0, 1, N); q = rng.random(N)
Bits, Att = np.zeros((N, NM)), np.zeros((N, NM)); Z = rng.normal(0, 1.5, (ATT, N))
for k in range(NM):
    b, a = packet_outcomes(s0, np.full(N, k), q, Z); Bits[:, k], Att[:, k] = b, a
def cell(policy, Tn=3000, n=40, lo=LO, hi=HI, g=None):  # policy(report, users) -> mcs per user, or None = OLLA
    g = g or np.random.default_rng(seed + 7); cen = g.uniform(lo, hi, (n, U)); s = cen + g.normal(0, 3, (n, U)); off = np.zeros((n, U)); thr = np.zeros((n, U)); slots = 0
    st = np.zeros((n, U), int); comb = np.zeros((n, U)); m = np.zeros((n, U), int); q = g.random((n, U)); rep = s + g.normal(0, 1, (n, U))
    for t in range(Tn):
        pend = st > 0; order = np.argsort(-pend.astype(float) + g.random((n, U)) * .5, axis=1); serve = np.zeros((n, U), bool)
        np.put_along_axis(serve, order[:, :C], True, axis=1)
        new = serve & ~pend; mo = np.clip(np.round(np.interp(rep - off, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1); mp = policy(rep) if policy is not None else mo
        mp = np.where(np.arange(U) % 2 == 1, mo, mp) if policy is not None else mo
        m = np.where(new, mp, m); q = np.where(new, g.random((n, U)), q); comb = np.where(new, 0, comb)
        comb = comb + serve * 10 ** (s / 10); ok = serve & (q < 1 - tbler(m, comb)); thr += ok * RATE[m]
        st = np.where(serve, np.where(ok, 0, st + 1), st); fail_out = st >= ATT; st = np.where(fail_out, 0, st)
        off = off + np.where(serve & new & ok, -.1, 0) + np.where(serve & new & ~ok, .9, 0); off = np.clip(off, -8, 8)
        rep = np.where(serve, s + g.normal(0, 1, (n, U)), rep); s = cen + PHI * (s - cen) + g.normal(0, 1.5, (n, U))
    return thr / Tn
lam = float(cell(None).sum(1).mean() / C)            # bits per slot the cell earns: price of a slot (measured, all-OLLA)
own, tot, eff = Bits, Bits - lam * Att, Bits / Att
mref = np.clip(np.round(np.interp(rep, [-5, 30], [0, NM - 1])).astype(int), 0, NM - 1); Aref = Att[np.arange(N), mref][:, None]   # slots the rule (OLLA, zero offset) would use on the same packet
SAFE = {mu: tot - mu * lam * np.maximum(0, Att - Aref) for mu in (1, 3)}
X = torch.tensor(rep[:, None] / 30, dtype=torch.float32)
def mlp(h): return nn.Sequential(nn.Linear(1, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, NM))
def fit(net, loss, it=4000):
    o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(it): i = torch.randint(0, N, (2048,)); l = loss(net(X[i]), i); o.zero_grad(); l.backward(); o.step()
    return net
T_own = fit(mlp(128), lambda p, i: ((p - torch.tensor(own[i.numpy()], dtype=torch.float32)) ** 2).mean())
T_tot = fit(mlp(128), lambda p, i: ((p - torch.tensor(tot[i.numpy()], dtype=torch.float32)) ** 2).mean())
T_eff = fit(mlp(128), lambda p, i: ((p - torch.tensor(eff[i.numpy()], dtype=torch.float32)) ** 2).mean())
with torch.no_grad(): Yo, Yt, Ye = T_own(X), T_tot(X), T_eff(X)
TS = {mu: fit(mlp(128), lambda p, i, mu=mu: ((p - torch.tensor(SAFE[mu][i.numpy()], dtype=torch.float32)) ** 2).mean()) for mu in SAFE}
with torch.no_grad(): YS = {mu: TS[mu](X) for mu in TS}
S = {"pd": fit(mlp(16), lambda p, i: nn.functional.cross_entropy(p, Yo[i].argmax(1))), "kd": fit(mlp(16), lambda p, i: ((p - Yo[i]) ** 2).mean()), "pd_eff": fit(mlp(16), lambda p, i: nn.functional.cross_entropy(p, Ye[i].argmax(1))), "kd_eff": fit(mlp(16), lambda p, i: ((p - Ye[i]) ** 2).mean()), "ckd": fit(mlp(16), lambda p, i: ((p - Yt[i]) ** 2).mean()), "ckd_safe1": fit(mlp(16), lambda p, i: ((p - YS[1][i]) ** 2).mean()), "ckd_safe3": fit(mlp(16), lambda p, i: ((p - YS[3][i]) ** 2).mean())}
def pol(net):
    return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
base = cell(None); res = {"lambda": lam, "seed": seed}
for k, net in S.items():
    with torch.no_grad(): d = cell(pol(net)) - base
    oth, mine = d[:, 1::2], d[:, 0::2]
    res[k] = dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()), others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist(), other_per=oth.mean(1).tolist())
    print("%-4s cell %+.4f | student users %+.4f | other users %+.4f, harmed (>1%%) %d of %d" % (k, res[k]["cell"], res[k]["student_users"], res[k]["other_users"], res[k]["others_harmed"], oth.size), flush=True)
print("lambda %.3f, all-OLLA cell throughput %.3f" % (lam, base.sum(1).mean())); json.dump(res, open(out, "w"))
