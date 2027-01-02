"""Baseline C for the shared cell: PPO-style actor-critic (stronger RL than the epsilon-greedy bandit of cell_baselines.py).
Reuses cell.py unchanged (exec of its source up to the evaluation), so simulator, link law, teachers and CausalKD student
are identical to the paper's shared-cell study. The decision is one MCS per packet (MCS is locked for retries), so an episode
is one packet: PPO here is a clipped policy-gradient learner with a learned value baseline on that one-step problem.
Arms (policy = mlp(16) as every student; value net = separate mlp(16) head, training only):
 ppo_sys_60k, ppo_sys_1500k : reward = own bits - lambda * slots used (same system-wide value as the CausalKD teacher)
 ppo_own_1500k              : reward = own bits
Hyperparameters fixed before running, not tuned: rollout 4096 packets, 4 epochs, minibatch 1024, clip 0.2, entropy 0.01,
Adam 3e-3, standardized advantages. Deterministic (argmax) policy at evaluation, as for all students.
Run: python3 cell_ppo.py SEED OUT.json   (from causalkd_cell_20261218)"""
import sys, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
src = open("cell.py").read(); cut = src.index("def pol(net):")
exec(compile(src[:cut], "cell.py", "exec"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ppo(budget, reward, seed_off, roll=4096, epochs=4, mb=1024, clip=0.2, ent=0.01, lr=3e-3):
    g = np.random.default_rng(seed + 2000 + seed_off); torch.manual_seed(seed + 2000 + seed_off)
    pi = mlp(16).to(dev); v = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)).to(dev)
    o = torch.optim.Adam(list(pi.parameters()) + list(v.parameters()), lr); used = 0
    while used < budget:
        n = min(roll, budget - used); used += n
        c_ = g.uniform(LO, HI, n); s_ = c_ + g.normal(0, 3, n); r_ = s_ + g.normal(0, 1, n); q_ = g.random(n); Z_ = g.normal(0, 1.5, (ATT, n))
        x = torch.tensor(r_[:, None] / 30, dtype=torch.float32, device=dev)
        with torch.no_grad():
            d = torch.distributions.Categorical(logits=pi(x)); a = d.sample(); lp0 = d.log_prob(a); v0 = v(x)[:, 0]
        b, at = packet_outcomes(s_, a.cpu().numpy(), q_, Z_)
        R = torch.tensor(reward(b, at), dtype=torch.float32, device=dev); A = R - v0; A = (A - A.mean()) / (A.std() + 1e-8)
        for _ in range(epochs):
            for i in torch.randperm(n, device=dev).split(mb):
                d = torch.distributions.Categorical(logits=pi(x[i])); ratio = (d.log_prob(a[i]) - lp0[i]).exp()
                lpg = -torch.min(ratio * A[i], ratio.clamp(1 - clip, 1 + clip) * A[i]).mean()
                lv = ((v(x[i])[:, 0] - R[i]) ** 2).mean(); l = lpg + 0.5 * lv - ent * d.entropy().mean()
                o.zero_grad(); l.backward(); o.step()
    return pi.cpu()

sysr = lambda b, at: b - lam * at
ownr = lambda b, at: b
NEW = {"ppo_sys_60k": ppo(60_000, sysr, 0), "ppo_sys_1500k": ppo(1_500_000, sysr, 1), "ppo_own_1500k": ppo(1_500_000, ownr, 2)}
ARMS = {"ckd": S["ckd"], "kd": S["kd"], **NEW}
def pol(net): return lambda r: net(torch.tensor(r[..., None] / 30, dtype=torch.float32)).argmax(-1).numpy()
base = cell(None); res = {"lambda": lam, "seed": seed, "device": str(dev)}
for k, net in ARMS.items():
    with torch.no_grad(): d = cell(pol(net)) - base
    oth, mine = d[:, 1::2], d[:, 0::2]
    res[k] = dict(cell=float(d.sum(1).mean()), student_users=float(mine.mean()), other_users=float(oth.mean()),
                  others_harmed=int((oth < -.01 * base[:, 1::2]).sum()), n_others=oth.size, cell_per=d.sum(1).tolist())
    print("%-14s cell %+.4f | student %+.4f | others %+.4f harmed %d/%d" % (k, res[k]["cell"], res[k]["student_users"], res[k]["other_users"], res[k]["others_harmed"], oth.size), flush=True)
json.dump(res, open(sys.argv[2], "w"))
