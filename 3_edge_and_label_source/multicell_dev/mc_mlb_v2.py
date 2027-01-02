"""DEV-ONLY principled redesign copy of mc_mlb_fix.py (23 Dec 2026), dir causalkd_multicell_redesign_20261223.
Base: causalkd_multicell_dev_fix_20261223/mc_mlb_fix.py (mc_mlb.py + FIX-1 centered z(), FIX-2 ACTDB env, FIX-3 argmin
CIO histogram). All changes below are DEV-ONLY (dev seed 996 only), not preregistered; the 19 Dec and 23 Dec fix dirs are
NOT modified. Report exact numbers honestly (win / tie / loss), no seed cherry-picking.
  V2-1 (X2/Xn neighbor load reports): feats() input dim d=4 -> d=6. For each cell the neighbor set = the cells that are
      the strongest alternative (2nd-highest RSRP+CIO) of that cell's handover-boundary UEs (top-2 gap < 6 dB); a cell
      with no boundary UE falls back to its strongest adjacent cell (max summed channel gain from its served UEs). Two
      local-report features are added: log1p(mean_neighbor_backlog)/8 and log1p(max_neighbor_backlog)/8, so the controller
      sees neighbor load as in the edge/ring setting.
  V2-2 (standard MLB action range): default ACT = [-3, 0, +3] dB (extreme -6 dB removed). Rules push/pull use the most
      negative / most positive ACT entry (argmin/argmax of ACT); A0 stays the 0 dB index. FIX-3 argmin CIO histogram kept.
  V2-3 (queue-scale label horizon): H = 15 epochs (300 TTI), configurable via env H (was hardcoded 5), so paired
      intervention labels capture queue-drain dynamics.
  V2-4 (clean safety term): the ckd_safe own-backlog penalty is DROPPED (it punished healthy offloading). New target
      ckd_tail with label = system mean cell backlog + 0.5 * max cell backlog over the same horizon (congestion-fairness
      tail). collect() additionally records per-cell backlog sums; the label is selected BEFORE z() centering (one
      Z_STATS entry per key/round instead of the old triple dict-literal evaluation, which logged stale labels).
Evaluated policies (DEV): no_mlb, mlb_rule, mlb_rule_backlog, kd_own, ckd, ckd_tail, sys_bandit_eq (sys_bandit_1x and
ckd_safe dropped from the DEV comparison; the sys_bandit_eq budget formula 2*H*NA*EP is unchanged).
SELFCHECK=1: 2-drop feature/normalization sanity check (shapes, Xn features non-zero, centered z std, NaN/index check).
Run: [SELFCHECK=1|GATE=1] python3 mc_mlb_v2.py SEED OUT.json [GPU]   (env: LAM, NDROP, EP, NEVAL, H, ACTDB)"""
import os, sys, json, math, time, numpy as np, torch, torch.nn as nn
SEED, OUT = int(sys.argv[1]), sys.argv[2]; dev = torch.device("cuda:%s" % (sys.argv[3] if len(sys.argv) > 3 else "1"))
torch.manual_seed(SEED); np.random.seed(SEED); t0 = time.time()
L = np.load("/home/rumanto/simulator/orchestration/causalkd_cell_20261218/linklaw.npz")
SD = torch.tensor(L["sinr_db"], dtype=torch.float32, device=dev); TB = torch.tensor(L["tbler"], dtype=torch.float32, device=dev)
RATE = torch.tensor(L["rate"], dtype=torch.float32, device=dev); NM = len(L["rate"])
ISD, HBS, HUT, FC, PTX, NOISE = 200., 10., 1.5, 3.5, 44., -174 + 10 * math.log10(20e6) + 9
NS, NC, NU, TTI = 19, 57, 570, 20; H = int(os.environ.get("H", "15"))                                       # V2-3: queue-scale horizon, env-configurable
ACT = torch.tensor([float(x) for x in os.environ.get("ACTDB", "-3,0,3").split(",")], device=dev); NA = len(ACT); A0 = int(torch.argmin(ACT.abs()))  # V2-2: default [-3,0,3]; 0 dB index
PUSH, PULL = int(torch.argmin(ACT)), int(torch.argmax(ACT))                                                # V2-2: strongest offload / strongest attraction entries
EYE = torch.eye(NC, device=dev).bool()
Z_STATS = []                                                                                      # FIX-1: raw vs centered std per z() call
LAM = float(os.environ.get("LAM", "0.10"))        # mean arrival per UE per TTI, in bits per resource element (the unit of the TBLER table rate)
BCAP = 200.                                       # buffer cap per UE (arrivals beyond it are dropped and counted)
NOISE_MW = 10 ** (NOISE / 10)

def layout(g):
    a1, a2 = np.array([ISD, 0.]), np.array([ISD / 2, ISD * math.sqrt(3) / 2])
    site = np.array([q * a1 + r * a2 for q in range(-2, 3) for r in range(-2, 3) if abs(q + r) <= 2])
    w = np.array([4 * ISD, math.sqrt(3) * ISD]); rot = lambda v, k: np.array([v[0] * math.cos(k * math.pi / 3) - v[1] * math.sin(k * math.pi / 3), v[0] * math.sin(k * math.pi / 3) + v[1] * math.cos(k * math.pi / 3)])
    shifts = np.array([[0., 0.]] + [rot(w, k) for k in range(6)]); R = ISD / math.sqrt(3)
    def in_hex(p): x, y = abs(p[0]), abs(p[1]); return y <= R * math.sqrt(3) / 2 and math.sqrt(3) * x + y <= math.sqrt(3) * R
    U = []
    while len(U) < NU // 3:                                   # uniform users
        p = g.uniform(-R, R, 2)
        if in_hex(p) and math.hypot(*p) >= 10: U.append(site[len(U) % NS] + p)
    hot_sites = g.choice(NS, NS, replace=True); hot_sec = g.integers(0, 3, NS)  # one hotspot centre per hotspot (19 hotspots)
    centres = []
    for s, k in zip(hot_sites, hot_sec):
        while True:
            rr, th = g.uniform(30, R * .8), math.radians(30 + 120 * k + g.uniform(-50, 50))
            p = np.array([rr * math.cos(th), rr * math.sin(th)])
            if in_hex(p): centres.append(site[s] + p); break
    while len(U) < NU:                                        # clustered users, radius 40 m
        c = centres[(len(U) - NU // 3) % len(centres)]; rr, th = 40 * math.sqrt(g.random()), g.uniform(0, 2 * math.pi)
        U.append(c + np.array([rr * math.cos(th), rr * math.sin(th)]))
    U = np.array(U)
    d = U[:, None, None, :] - (site[None, :, None, :] + shifts[None, None, :, :]); dist = np.linalg.norm(d, axis=-1)
    k = dist.argmin(-1); d2 = np.take_along_axis(dist, k[..., None], -1)[..., 0]; vec = np.take_along_axis(d, k[..., None, None].repeat(2, -1), 2)[:, :, 0]
    d2 = np.maximum(d2, 10.); d3 = np.hypot(d2, HBS - HUT); dbp = 4 * (HBS - 1) * (HUT - 1) * FC * 1e9 / 3e8
    los_pl = np.where(d2 <= dbp, 32.4 + 21 * np.log10(d3) + 20 * np.log10(FC), 32.4 + 40 * np.log10(d3) + 20 * np.log10(FC) - 9.5 * np.log10(dbp ** 2 + (HBS - HUT) ** 2))
    nlos_pl = np.maximum(los_pl, 35.3 * np.log10(d3) + 22.4 + 21.3 * np.log10(FC) - 0.3 * (HUT - 1.5))
    plos = np.where(d2 <= 18, 1., 18 / d2 + np.exp(-d2 / 36) * (1 - 18 / d2)); los = g.random(d2.shape) < plos
    pl = np.where(los, los_pl + g.normal(0, 4, d2.shape), nlos_pl + g.normal(0, 7.82, d2.shape))
    ang = np.degrees(np.arctan2(vec[..., 1], vec[..., 0])); G = np.zeros((NU, NC))
    for s in range(3):
        phi = (ang - (30 + 120 * s) + 180) % 360 - 180; G[:, s::3] = PTX + 8 - np.minimum(12 * (phi / 65) ** 2, 30) - pl
    return torch.tensor(G, dtype=torch.float32)

def tbler(m, sinr_db):
    i = ((sinr_db - SD[0]) / .25).round().long().clamp(0, len(SD) - 1); return TB[m, i]
def mcs_for(sinr_db):
    i = ((sinr_db - SD[0]) / .25).round().long().clamp(0, len(SD) - 1); ok = TB[:, i] <= .1
    idx = torch.arange(NM, device=dev).view(-1, *[1] * sinr_db.dim()); return torch.where(ok, idx, -1).amax(0).clamp(min=0)

class Net:
    def __init__(s, drops):
        s.Gdb = torch.stack(drops).to(dev); s.G = 10 ** (s.Gdb / 10); s.B = s.G.shape[0]
        s.buf = torch.zeros(s.B, NU, device=dev); s.Rbar = torch.full((s.B, NU), .5, device=dev); s.off = torch.zeros(s.B, NU, device=dev)
        s.assoc(torch.zeros(s.B, NC, device=dev)); s.home = s.sv.clone()
    def state(s): return (s.buf.clone(), s.Rbar.clone(), s.off.clone())
    def set_state(s, st): s.buf, s.Rbar, s.off = [x.clone() for x in st]
    def assoc(s, cio):
        s.sv = (s.Gdb + cio[:, None, :]).argmax(-1); s.mask = torch.nn.functional.one_hot(s.sv, NC).bool(); s.nue = s.mask.sum(1).float()
    def feats(s, cio):
        s.assoc(cio); n = s.nue.clamp(min=1)
        P = s.G; S = (P * s.mask).sum(-1); gs = 10 * torch.log10(S / (P.sum(-1) - S + NOISE_MW))          # worst-case (all cells on) SINR
        m_sinr = (gs[:, :, None] * s.mask).sum(1) / n
        top2 = (s.Gdb + cio[:, None, :]).topk(2, -1); j2 = top2.indices[..., 1]                            # strongest alternative cell per UE
        edge = ((top2.values[..., 0] - top2.values[..., 1]) < 6).float()
        n_edge = (edge[:, :, None] * s.mask).sum(1); bl = (s.buf[:, :, None] * s.mask).sum(1)              # per-cell backlog, B x C
        # V2-1: X2/Xn neighbor set = strongest alternatives of this cell's handover-boundary UEs; cells with no boundary
        # UE fall back to their strongest adjacent cell (max summed channel gain from their served UEs).
        e_c = edge[:, :, None] * s.mask.float()                                                            # boundary weight per (UE, serving cell)
        W = torch.zeros(s.B, NC, NC, device=dev).scatter_add_(2, j2[:, None, :].expand(-1, NC, -1), e_c.transpose(1, 2))
        adj = torch.einsum("buc,buj->bcj", s.mask.float(), s.G).masked_fill(EYE, -1.)                      # coupling serving(c) -> candidate(j)
        fb = adj.argmax(-1)
        nbset = (W > 0) | (torch.nn.functional.one_hot(fb, NC).bool() & (W.sum(2) == 0).unsqueeze(-1))
        mean_nb = (nbset.float() * bl[:, None, :]).sum(2) / nbset.float().sum(2).clamp(min=1)
        max_nb = torch.where(nbset, bl[:, None, :], torch.full_like(bl[:, None, :], -1.)).max(2).values
        return torch.stack([m_sinr / 30, s.nue / 30, n_edge / 30, torch.log1p(bl) / 8, torch.log1p(mean_nb) / 8, torch.log1p(max_nb) / 8], -1)  # d=6
    def epoch(s, cio, gen):
        """TTI TTIs with CIO cio; returns per-UE mean backlog over the epoch, bits delivered, bits dropped"""
        s.assoc(cio); bl_sum = torch.zeros(s.B, NU, device=dev); deliv = torch.zeros(s.B, NU, device=dev); drop = torch.zeros(s.B, NU, device=dev)
        for t in range(TTI):
            arr = torch.poisson(torch.full((s.B, NU), LAM * 4, device=dev), generator=gen) / 4                 # packets of LAM/4 * 4 granularity
            s.buf = s.buf + arr; ex = (s.buf - BCAP).clamp(min=0); drop += ex; s.buf = s.buf - ex
            has = s.buf > 0
            P = s.G; S = (P * s.mask).sum(-1)
            cell_on = ((has[:, :, None] & s.mask).sum(1) > 0).float()                                        # B x C
            gs_est = 10 * torch.log10(S / ((P * cell_on[:, None, :]).sum(-1) - S * (cell_on.gather(1, s.sv)) + NOISE_MW))
            cqi = gs_est + torch.randn(s.B, NU, generator=gen, device=dev)
            est = RATE[mcs_for(cqi - s.off)]
            metric = torch.where(s.mask & has[:, :, None], (est / s.Rbar)[:, :, None], torch.full_like(s.mask, -1., dtype=torch.float32))
            sched = metric.argmax(1); on = cell_on                                                           # B x C
            Gs = torch.gather(s.G, 1, sched[:, :, None].expand(-1, -1, NC))
            h = -torch.log(torch.rand(s.B, NC, NC, generator=gen, device=dev).clamp(min=1e-9))
            rx = Gs * h * on[:, None, :]; sig = torch.diagonal(rx, dim1=1, dim2=2); sinr = 10 * torch.log10(sig / (rx.sum(-1) - sig + NOISE_MW) + 1e-12)
            m = mcs_for(torch.gather(cqi, 1, sched) - torch.gather(s.off, 1, sched))
            ok = torch.rand(s.B, NC, generator=gen, device=dev) < 1 - tbler(m, sinr)
            cap = ok * RATE[m] * on; bsched = torch.gather(s.buf, 1, sched); served = torch.minimum(cap, bsched)
            r = torch.zeros(s.B, NU, device=dev).scatter_add(1, sched, served); s.buf = s.buf - r; deliv += r
            dof = torch.zeros(s.B, NU, device=dev).scatter_add(1, sched, torch.where(ok, -.1, .9) * on)
            s.off = (s.off + dof).clamp(-8, 8); s.Rbar = .98 * s.Rbar + .02 * r
            bl_sum += s.buf
        return bl_sum / TTI, deliv, drop

def mlp(h, d=6): return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, NA)).to(dev)  # V2-1: d=6
def fit(net, X, Y, it=4000):
    o = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(it):
        i = torch.randint(0, len(X), (2048,), device=dev); l = ((net(X[i]) - Y[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    return net
def policy(net):
    if net is None: return lambda F: torch.full(F.shape[:2], A0, dtype=torch.long, device=dev)
    if net == "mlb_rule":            # threshold MLB on own load: busy cells push UEs out, light cells pull UEs in
        return lambda F: torch.where(F[..., 1] * 30 > 14, PUSH, torch.where(F[..., 1] * 30 < 6, PULL, A0)).long()   # V2-2: ACT-entry indices
    if net == "mlb_rule_backlog":    # threshold MLB on own backlog
        return lambda F: torch.where(F[..., 3] * 8 > 5, PUSH, torch.where(F[..., 3] * 8 < 2, PULL, A0)).long()
    return lambda F: net(F).argmax(-1)
def act_of(N, pol):
    cio = torch.zeros(N.B, NC, device=dev)
    for _ in range(2): F = N.feats(cio); cio = ACT[pol(F)]
    return N.feats(cio), cio

def collect(pol, n_drop, epochs, g, gen, warm=10):
    N = Net([layout(g) for _ in range(n_drop)]); X, own, tot, cell = [], [], [], []
    for e in range(warm + epochs):
        F, cio = act_of(N, pol)
        if e < warm: N.epoch(cio, gen); continue
        c = torch.tensor(g.integers(0, NC, N.B), device=dev); st = N.state(); gs = gen.get_state(); res = []
        for a in range(NA):
            N.set_state(st); gen.set_state(gs); c2 = cio.clone(); c2[torch.arange(N.B), c] = ACT[a]
            bl, _, _ = N.epoch(c2, gen); m_c = N.mask[torch.arange(N.B), :, c]; o_ = (bl * m_c).sum(1) / m_c.sum(1).clamp(min=1); t_ = bl.sum(1); cb_ = (bl[:, :, None] * N.mask).sum(1)
            for _ in range(H - 1):
                _, ci = act_of(N, pol); bl, _, _ = N.epoch(ci, gen); o_ = o_ + (bl * m_c).sum(1) / m_c.sum(1).clamp(min=1); t_ = t_ + bl.sum(1); cb_ = cb_ + (bl[:, :, None] * N.mask).sum(1)
            res.append((-o_, -t_, -cb_))
        N.set_state(st); gen.set_state(gs); N.epoch(cio, gen)
        X.append(F[torch.arange(N.B), c]); own.append(torch.stack([r[0] for r in res], 1)); tot.append(torch.stack([r[1] for r in res], 1)); cell.append(torch.stack([r[2] for r in res], 1))
    return torch.cat(X), torch.cat(own), torch.cat(tot), torch.cat(cell)   # V2-4: per-cell backlog totals for the tail label

def bandit(pol_others, n_drop, epochs, g, gen, eps=.1, warm=10):
    N = Net([layout(g) for _ in range(n_drop)]); net = mlp(16); o = torch.optim.Adam(net.parameters(), 3e-3); X, A, R = [], [], []
    for e in range(warm + epochs):
        F, cio = act_of(N, pol_others)
        if e < warm: N.epoch(cio, gen); continue
        if (e - warm) % 2000 == 0: print("bandit epoch %d/%d %.0fs" % (e - warm, epochs, time.time() - t0), flush=True)
        c = torch.tensor(g.integers(0, NC, N.B), device=dev); x = F[torch.arange(N.B), c]
        with torch.no_grad(): a = net(x).argmax(-1)
        a = torch.where(torch.rand(N.B, device=dev) < eps, torch.randint(0, NA, (N.B,), device=dev), a)
        c2 = cio.clone(); c2[torch.arange(N.B), c] = ACT[a]; bl, _, _ = N.epoch(c2, gen)
        X.append(x); A.append(a); R.append(-bl.sum(1))
    Xc, Ac, Rc = torch.cat(X), torch.cat(A), torch.cat(R); Rc = (Rc - Rc.mean()) / (Rc.std() + 1e-6)
    for _ in range(4000):
        i = torch.randint(0, len(Xc), (2048,), device=dev); p = net(Xc[i]).gather(1, Ac[i][:, None])[:, 0]
        l = ((p - Rc[i]) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    return net

def train_students(n_drop, epochs, g, gen, rounds=2):
    S = {}; others = {"own": policy(None), "ckd": policy(None), "ckd_tail": policy(None)}; nlab = 0                  # V2-4
    for rnd in range(rounds):
        for k in ("own", "ckd", "ckd_tail"):
            X, own, tot, cell = collect(others[k], n_drop, epochs, g, gen); nlab += len(X)
            tail = cell.mean(-1) + 0.5 * cell.max(-1).values                       # V2-4: sys mean cell backlog + 0.5 * max cell backlog
            ys = {"own": own, "ckd": tot, "ckd_tail": tail}[k]                     # select BEFORE z() (no stale triple evaluation)
            def z(y):                                                                             # FIX-1: centered action-difference scaling
                yc = y - y.mean(1, keepdim=True)
                st = dict(key=k, round=rnd + 1, raw_y_std=float(y.std()), centered_yc_std=float(yc.std()))
                Z_STATS.append(st)
                print("z-norm %s round %d: raw y.std() %.6f vs centered yc.std() %.6f (ratio %.3f)" % (k, rnd + 1, st["raw_y_std"], st["centered_yc_std"], st["raw_y_std"] / st["centered_yc_std"]), flush=True)
                return yc / (yc.std() + 1e-6)
            Y = z(ys)
            T = fit(mlp(128), X, Y)
            with torch.no_grad(): YT = T(X)
            S[k] = fit(mlp(16), X, YT); others[k] = policy(S[k])
        print("round %d trained (%d labelled states) %.0fs" % (rnd + 1, nlab, time.time() - t0), flush=True)
    return S, nlab

@torch.no_grad()
def evaluate(pols, n_drop, epochs, g, seed_eval, warm=10):
    drops = [layout(g) for _ in range(n_drop)]; out = {}
    for k, pol in pols.items():
        N = Net(drops); gen = torch.Generator(device=dev); gen.manual_seed(seed_eval)
        BL = torch.zeros(N.B, NU, device=dev); DL = torch.zeros(N.B, NU, device=dev); DR = torch.zeros(N.B, NU, device=dev); A = torch.zeros(NA, device=dev)
        for e in range(warm + epochs):
            F, cio = act_of(N, pol); bl, dl, dr = N.epoch(cio, gen)
            if e >= warm: BL += bl; DL += dl; DR += dr; A += torch.nn.functional.one_hot((cio[..., None] - ACT.view(1, 1, NA)).abs().argmin(-1), NA).float().sum((0, 1))  # FIX-3
        delay = (BL / epochs) / LAM                                   # Little's law: mean delay in TTIs per UE
        hm = torch.nn.functional.one_hot(N.home, NC).float(); nh = hm.sum(1)
        cdel = (delay[:, :, None] * hm).sum(1) / nh.clamp(min=1)       # cells identified by their CIO-0 users
        out[k] = dict(delay=delay.cpu().numpy(), cell=cdel.cpu().numpy(), nh=nh.cpu().numpy(), drop=float(DR.sum() / (DL.sum() + DR.sum())), actions=(A / A.sum()).cpu().numpy())
    return out

def summarize(ev, base_key="no_mlb"):
    b = ev[base_key]; res = {}
    for k, v in ev.items():
        d, db = v["delay"], b["delay"]; act = v["nh"] > 0
        res[k] = dict(mean_delay=float(d.mean()), p95_delay=float(np.percentile(d, 95)), drop_share=v["drop"],
                      d_mean_delay_per_drop=(d.mean(1) - db.mean(1)).tolist(), d_p95_per_drop=(np.percentile(d, 95, axis=1) - np.percentile(db, 95, axis=1)).tolist(),
                      cells_harmed=int(((v["cell"] > 1.01 * b["cell"] + 1e-9) & act).sum()), n_cells=int(act.sum()),
                      ues_harmed=int((d > 1.01 * db + 1e-9).sum()), n_ues=int(d.size), actions=v["actions"].tolist())
        print("%-16s delay %.2f TTI | p95 %.2f | drop %.4f | dDelay %+.3f | cells harmed %d/%d | UEs harmed %d/%d | CIO use %s" % (k, d.mean(), np.percentile(d, 95), v["drop"],
              (d.mean(1) - db.mean(1)).mean(), res[k]["cells_harmed"], act.sum(), res[k]["ues_harmed"], d.size, np.round(v["actions"], 2)), flush=True)
    return res

if __name__ == "__main__":
    g = np.random.default_rng(SEED); gen = torch.Generator(device=dev); gen.manual_seed(SEED)
    NDROP, EP, NEVAL = int(os.environ.get("NDROP", "32")), int(os.environ.get("EP", "150")), int(os.environ.get("NEVAL", "20"))
    if os.environ.get("SELFCHECK") == "1":                                                     # task-1 sanity check, 2 drops
        N = Net([layout(g) for _ in range(2)]); gen2 = torch.Generator(device=dev); gen2.manual_seed(SEED + 1)
        for _ in range(5): N.epoch(torch.zeros(N.B, NC, device=dev), gen2)
        F, _ = act_of(N, policy(None)); y = torch.randn(4, NA, device=dev); yc = y - y.mean(1, keepdim=True)
        chk = dict(feat_dim=int(F.shape[-1]), feat_shape=list(F.shape), feat_nan=int(torch.isnan(F).sum()),
                   xn_mean_nonzero_frac=float((F[..., 4] > 0).float().mean()), xn_mean_range=[float(F[..., 4].min()), float(F[..., 4].max())],
                   xn_max_nonzero_frac=float((F[..., 5] > 0).float().mean()), xn_max_range=[float(F[..., 5].min()), float(F[..., 5].max())],
                   own_backlog_feat_range=[float(F[..., 3].min()), float(F[..., 3].max())],
                   z_raw_global_std=float(y.std()), z_centered_global_std=float(yc.std()),
                   act_db=ACT.tolist(), push_idx=PUSH, pull_idx=PULL, a0_idx=A0, H=H, lam=LAM, gpu=torch.cuda.get_device_name(dev))
        print(json.dumps(chk), flush=True); json.dump(chk, open(OUT, "w")); print("selfcheck %.0fs" % (time.time() - t0)); sys.exit()
    rules = {"no_mlb": policy(None), "mlb_rule": policy("mlb_rule"), "mlb_rule_backlog": policy("mlb_rule_backlog")}
    if os.environ.get("GATE") == "1":
        ev = evaluate(rules, NEVAL, 100, np.random.default_rng(SEED + 9000), SEED + 9000); res = summarize(ev); res["lam"] = LAM; res["act_db"] = ACT.tolist(); res["H"] = H
        res["gpu"] = torch.cuda.get_device_name(dev); res["runtime_s"] = time.time() - t0
        json.dump(res, open(OUT, "w")); print("time %.0fs" % (time.time() - t0)); sys.exit()
    S, nlab = train_students(NDROP, EP, g, gen)
    A8 = bandit(policy(S["ckd"]), NDROP, 2 * H * NA * EP, g, gen)
    pols = dict(rules, kd_own=policy(S["own"]), ckd=policy(S["ckd"]), ckd_tail=policy(S["ckd_tail"]), sys_bandit_eq=policy(A8))   # V2-4 policy set
    ev = evaluate(pols, NEVAL, 100, np.random.default_rng(SEED + 9000), SEED + 9000); res = summarize(ev)
    res.update(lam=LAM, seed=SEED, ndrop=NDROP, ep=EP, neval=NEVAL, H=H, labelled_states=nlab, act_db=ACT.tolist(), z_norm=Z_STATS,
               gpu=torch.cuda.get_device_name(dev), runtime_s=time.time() - t0)
    print("time %.0fs" % (time.time() - t0)); json.dump(res, open(OUT, "w"))
