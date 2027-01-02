"""EXPLORATORY diagnosis, part 2: split the cost error by whether work is forwarded to a neighbor whose queue is not empty.
EXPLORATORY diagnosis (after seeing results): where is the learned log model wrong?
Refits the same world model (same seed, same RNG order as the wm_obs:1 / wm_rule:1 run), then compares its one-step error on logged
transitions with its error on transitions the policy trained through it actually visits in the true system (donor validation rings)."""
import sys
F="/home/rumanto/simulator/orchestration/causalkd_cesnet_logmodel_capfix_20261224/logs/hid_ckd.py"
SD,GG,ARM=sys.argv[1:4]; sys.argv=["hid_ckd.py",SD,"none",GG,ARM+":1"]
exec(open(F).read().split("\nP, Z = {}, None")[0].replace("os.path.abspath(__file__)","'%s'"%F))
obs=ARM=="wm_obs"; Z=logs(); W=fit_world(Z,obs)
T=Net((128,128)); T.load_state_dict(torch.load(os.path.dirname(F)+"/htest/g%s_s%s_%s.pt"%(GG,SD,ARM))["teacher_"+ARM+"@1"])
TI=Net((128,128)); TI.load_state_dict(torch.load("/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/logs/htest/g%s_s%s_int.pt"%(GG,SD))["teacher_int"])

def split(nm,a,q,l,r,q2,c,pc):
    m=((l>.01*a)&(q2[...,L]>0))|((r>.01*a)&(q2[...,Rt]>0)); big=((l>.01*a)&(q2[...,L]>1))|((r>.01*a)&(q2[...,Rt]>1)); err=(c-pc)
    print("RES2 %-22s forwards >1%% to a neighbor with queue>0: %.3f%% of steps, queue>1: %.4f%% | true cost there %.3f, predicted %.3f | elsewhere true %.4f predicted %.4f | share of total cost error from those steps %.2f"%(nm,100*m.float().mean(),100*big.float().mean(),c[m].mean(),pc[m].mean(),c[~m].mean(),pc[~m].mean(),float(err[m].sum()/err.sum())),flush=True)
def go(nm,net):
    global HB; R=[]
    with torch.no_grad():
        for b,d,s in VB:
            n=len(b); A=XV[b,:,(d-7)*D:(d+1)*D]*s[:,None,None]; Hs=HV[b,:,(d-7)*D:(d+1)*D]; o7=7*D; q=torch.zeros(n,E); lt=A[:,:,o7-1]
            for k in range(D):
                t=o7+k; HB=Hs[:,:,t]; a=A[:,:,t]; o=net(feats(a,q,lt,A[:,:,t-D],A[:,:,k],k)); l,r=a*o[...,0]*o[...,1],a*o[...,0]*(1-o[...,1])
                q2,l2,c=true_step(a,q,l,r); R.append((a,q,l,r,q2,c,W(a,q,l,r,0.)[2])); q,lt=q2,l2
    split(nm,*[torch.stack(z) for z in zip(*R)])
print("RES2 seed",SD,"G",GG,ARM)
x,a,q,l,r,q2,l2,c,hb=Z; i=torch.arange(0,len(a),20); P=[]
with torch.no_grad():
    for t in i.tolist(): HB=hb[t]; P.append(W(a[t],q[t],l[t],r[t],0.)[2])
split("logged transitions",a[i],q[i],l[i],r[i],q2[i],c[i],torch.stack(P)); go("its own teacher",T); go("intervention teacher",TI)
