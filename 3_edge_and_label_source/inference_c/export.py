import torch,torch.nn as nn,numpy as np
torch.manual_seed(1)
def mlp(n): return nn.Sequential(nn.Linear(n[0],n[1]),nn.ReLU(),nn.Linear(n[1],n[2]),nn.ReLU(),nn.Linear(n[2],n[3]))
P=torch.load("/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/edge/nets/s14.pt")
for nm,n,k in(("cell_teacher",(1,128,128,25),None),("cell_student",(1,16,16,25),None),("edge_teacher",(11,128,128,2),"teacher_total"),("edge_student",(11,24,24,2),"kd_total")):
    m=mlp(n)
    if k: m.load_state_dict({a.replace("f.",""):b for a,b in P[k].items()})
    x=torch.rand(512,n[0])
    with torch.no_grad(): y=m(x)
    with open(nm+".bin","wb") as f:
        np.array(n,"i4").tofile(f)
        for i in(0,2,4): m[i].weight.detach().numpy().T.astype("f4").copy(order="C").tofile(f); m[i].bias.detach().numpy().astype("f4").tofile(f)
        x.numpy().astype("f4").tofile(f); y.numpy().astype("f4").tofile(f)
