"""EXPLORATORY diagnosis (after seeing results): where is the learned log model wrong?
Refits the same world model (same seed, same RNG order as the wm_obs:1 / wm_rule:1 run), then compares its one-step error on logged
transitions with its error on transitions the policy trained through it actually visits in the true system (donor validation rings)."""
import sys
F="/home/rumanto/simulator/orchestration/causalkd_cesnet_logmodel_capfix_20261224/logs/hid_ckd.py"
SD,GG,ARM=sys.argv[1:4]; sys.argv=["hid_ckd.py",SD,"none",GG,ARM+":1"]
exec(open(F).read().split("\nP, Z = {}, None")[0].replace("os.path.abspath(__file__)","'%s'"%F))
obs=ARM=="wm_obs"; Z=logs(); W=fit_world(Z,obs)
T=Net((128,128)); T.load_state_dict(torch.load(os.path.dirname(F)+"/htest/g%s_s%s_%s.pt"%(GG,SD,ARM))["teacher_"+ARM+"@1"])
TI=Net((128,128)); TI.load_state_dict(torch.load("/home/rumanto/simulator/orchestration/causalkd_cesnet_fix_20261219/logs/htest/g%s_s%s_int.pt"%(GG,SD))["teacher_int"])
def probe(net):
    global HB; R=[]
    with torch.no_grad():
        for b,d,s in VB:
            n=len(b); A=XV[b,:,(d-7)*D:(d+1)*D]*s[:,None,None]; Hs=HV[b,:,(d-7)*D:(d+1)*D]; o7=7*D
            qt=torch.zeros(n,E); lt=A[:,:,o7-1]; qm,lm=qt.clone(),lt.clone()
            for k in range(D):
                t=o7+k; HB=Hs[:,:,t]; a=A[:,:,t]; x=feats(a,qt,lt,A[:,:,t-D],A[:,:,k],k); o=net(x); l,r=a*o[...,0]*o[...,1],a*o[...,0]*(1-o[...,1])
                q2,l2,c=true_step(a,qt,l,r); p2,pl,pc=W(a,qt,l,r,0.)
                xm=feats(a,qm,lm,A[:,:,t-D],A[:,:,k],k); om=net(xm); qm,lm,cm=W(a,qm,a*om[...,0]*om[...,1],a*om[...,0]*(1-om[...,1]),0.)
                R.append(torch.stack([(p2-q2),q2,c,pc,cm,qm,(l+r)/a.clamp(min=1e-6)],-1)); qt,lt=q2,l2
    return torch.cat([z.reshape(-1,7) for z in R])
x,a,q,l,r,q2,l2,c,hb=Z; i=torch.randperm(q2.numel())[:200000]
print("RES seed",SD,"G",GG,ARM,"| logged: queue p50 %.3f p99 %.2f max %.1f, share moved mean %.3f"%(q2.flatten()[i].median(),q2.flatten()[i].quantile(.99),q2.max(),((l+r)/a.clamp(min=1e-6)).flatten()[i].mean()))
for nm,net in (("its own teacher",T),("intervention teacher",TI)):
    P=probe(net); e=P[:,0]; hi=P[:,1]>1
    print("RES   %-21s true cost %.4f | one-step predicted cost %.4f | cost in model rollout %.4f | one-step queue bias %+.4f |abs| %.4f ; when queue>1: bias %+.3f (share %.3f) | true queue mean %.3f, model-rollout queue mean %.3f | share moved %.3f"%(nm,P[:,2].mean(),P[:,3].mean(),P[:,4].mean(),e.mean(),e.abs().mean(),e[hi].mean() if hi.any() else 0,hi.float().mean(),P[:,1].mean(),P[:,5].mean(),P[:,6].mean()),flush=True)
