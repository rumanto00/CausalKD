"""C2 shared code. Loads the unchanged cell.py (exec up to its evaluation, as cell_ppo.py does) and the
unchanged ppo() of cell_ppo.py (exec of its source), so simulator, link law, teachers, CausalKD student and PPO update are identical
to baseline C. Adds: a paired cell evaluation helper and a per-packet proxy on a fresh held-out intervention set (descriptive only).
Usage inside a script: SEED = int(sys.argv[1]); import c2_common as C; C.load(SEED)"""
import sys, numpy as np, torch
G = {}
def load(seed):
    argv = sys.argv; sys.argv = ["cell.py", str(seed), "/dev/null"]; torch.set_num_threads(1)
    src = open("cell.py").read(); exec(compile(src[:src.index("def pol(net):")], "cell.py", "exec"), G)
    ps = open("cell_ppo.py").read(); exec(compile(ps[ps.index("dev = torch.device"):ps.index("sysr = lambda")], "cell_ppo.py", "exec"), G)
    sys.argv = argv; lam = G["lam"]
    G["sysr"] = lambda b, at: b - lam * at; G["ownr"] = lambda b, at: b
    h = np.random.default_rng(seed + 55555); M = 100000; LO, HI, ATT, NM = G["LO"], G["HI"], G["ATT"], G["NM"]
    hs = h.uniform(LO, HI, M) + h.normal(0, 3, M); G["hr"] = hs + h.normal(0, 1, M); hq = h.random(M); hZ = h.normal(0, 1.5, (ATT, M))
    HB, HA = np.zeros((M, NM)), np.zeros((M, NM))
    for k in range(NM): b, a = G["packet_outcomes"](hs, np.full(M, k), hq, hZ); HB[:, k], HA[:, k] = b, a
    G["HT"] = HB - lam * HA; G["base"] = G["cell"](None); return G
def pol(net): return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
def evaluate(net):
    with torch.no_grad():
        d = G["cell"](pol(net)) - G["base"]; m = net(torch.tensor(G["hr"][:, None] / 30, dtype=torch.float32)).argmax(-1).numpy()
    oth, mine, base = d[:, 1::2], d[:, 0::2], G["base"]
    return dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()),
                others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist(),
                proxy=float(G["HT"][np.arange(len(m)), m].mean()), mean_mcs=float(m.mean()))
