"""K2: does the student stay good when the NEIGHBOURS' policy changes at deployment?
Students were trained with every node running the learned policy. Here every other node (4 of 8) runs the student,
the other 4 run a different policy: 'rule' (best global rule of 122), 'none' (no sharing), 'greedy' (sends all load above 0.6, half to each side).
Arms (same 938-parameter student, same inputs; only the training signal differs):
 ckd = kd_int (CausalKD, interventions in the simulator), serra = kd_wm_rule@1 (mechanism learned from logs + uncertainty penalty, Serra-like),
 own = kd_own (effect on own users only), assoc = kd_q_rule@100 (association label from logs).
Run: python3 k2_eval.py GROUP RINGSEED DAYS OUT.json  label=file:key ...   (one label per arm per seed; labels like ckd@s7)"""
import sys, os, json
I = "/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/edge"; ARG = sys.argv[1:]; GR, RS, DAYS, OUT = ARG[0], int(ARG[1]), int(ARG[2]), os.path.abspath(ARG[3])
ARMS = [(a.split("=")[0], os.path.abspath(a.split("=")[1].rsplit(":", 1)[0]), a.split("=")[1].rsplit(":", 1)[1]) for a in ARG[4:]]
sys.argv = ["x", GR, str(RS), OUT]; exec(open(I + "/eval_ckd.py").read().split("\nimport json")[0].replace("os.path.abspath(__file__)", "'%s/eval_ckd.py'" % I))
import json
NR = 60; B = rings(G[GR], NR, np.random.default_rng(RS)); DN = rings(G["donor"], 60, np.random.default_rng(4321)); M = torch.zeros(E, dtype=torch.bool); M[::2] = True
def nb_policy(kind, c):
    if kind == "rule": return lambda a, q, l, y, w, k: srule(a, q, l, y, c.view(1, 1, 5))
    if kind == "none": return lambda a, q, l, y, w, k: (0 * a, 0 * a)
    return lambda a, q, l, y, w, k: (lambda x: (x / 2, x / 2))(torch.minimum(a, (a + q - .6).clamp(min=0)))
def mixed(N, other):
    def f(a, q, last, y, w, k):
        o = N(feats(a, q, last, y, w, k)); sl, sr = a * o[..., 0] * o[..., 1], a * o[..., 0] * (1 - o[..., 1]); ol, orr = other(a, q, last, y, w, k)
        return torch.where(M, sl, ol), torch.where(M, sr, orr)
    return f
nets = {}
for lab, f, k in ARMS:
    sd = torch.load(f); N = Net((24, 24)); N.load_state_dict(sd[k]); nets[lab] = N
res = []
for sc in (2.5, 3.0, 3.5):
    gi = int(run(DN * sc, 49, 14, lambda a, q, l, y, w, k: srule(a, q, l, y, CT[:, None, :]), len(cand)).mean((-1, -2)).argmax()); A = B * sc
    for kind in ("rule", "none", "greedy"):
        other = nb_policy(kind, CT[gi]); base = run(A, 63, DAYS, other, 1)[0]          # every node on the neighbour policy
        for lab, N in nets.items():
            d = run(A, 63, DAYS, mixed(N, other), 1)[0] - base; res.append(dict(load=sc, nb=kind, arm=lab, node=d.tolist()))
            print("load %.1f nb %-6s %-12s ring %+.4f | student nodes %+.4f, other nodes %+.4f, other nodes harmed >0.002 %3d of %d" % (sc, kind, lab, d.mean(), d[:, M].mean(), d[:, ~M].mean(), (d[:, ~M] < -.002).sum(), d[:, ~M].numel()), flush=True)
        json.dump(res, open(OUT, "w"))
# summary: arm differences, bootstrap over rings, seeds averaged (labels arm@seed)
rb = np.random.default_rng(0); b = rb.integers(0, NR, (10000, NR))
for sc in (2.5, 3.0, 3.5):
    for kind in ("rule", "none", "greedy"):
        P = {}
        for r in res:
            if r["load"] == sc and r["nb"] == kind: P.setdefault(r["arm"].split("@")[0], []).append(np.array(r["node"]).mean(1))
        P = {k: np.array(v) for k, v in P.items()}; s = "load %.1f nb %-6s |" % (sc, kind)
        for a1, a2 in (("ckd", "assoc"), ("ckd", "serra"), ("ckd", "own")):
            if a1 in P and a2 in P and P[a1].shape == P[a2].shape: x = P[a1] - P[a2]; m = x.mean(0)[b].mean(1); s += " %s-%s %+.4f [%+.4f, %+.4f] |" % (a1, a2, x.mean(), *np.quantile(m, (.025, .975)))
        print(s, flush=True)
