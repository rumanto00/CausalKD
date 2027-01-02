"""Exploratory interventions. Reuses replay.py's model definitions and inputs."""
from pathlib import Path
exec(Path(__file__).with_name("replay.py").read_text().rsplit("@torch.no_grad()",1)[0])
# learned teacher for selected actions, all policies evaluate their own history
# S, T, only focal, neighbors, other, cluster, dynamic, periodic, S scaled,T scaled
@torch.no_grad()
def run():
 n=210*D; start=63*D; u=ix==182
 focus=torch.tensor(u);near=focus[:,L]|focus[:,Rt]; O=torch.zeros_like(focus)
 masks=torch.stack([O,~O,focus,near,~(focus|near),focus|near,O,O,O,~O])
 # cap the focal site's evaluation-period mean at 1 (diagnostic only)
 scale=torch.where(focus,1/A[:,:,start:start+n].mean(-1).clamp(min=1),1.)
 factors=torch.ones(10,60,8); factors[8:]=scale
 q=torch.zeros_like(factors);last=A[None,:,:,start-1]*factors
 C=q.clone();Q=q.clone(); calls=torch.zeros(2);daily=[]
 ix0=torch.arange(480).reshape(60,8)
 for t in range(start,start+n):
  a=A[:,:,t]*factors
  x=feats(a,q,last,A[:,:,t-D]*factors,A[:,:,t-7*D]*factors,t%D)
  masks[6]=(q[6]>=1)|(last[6,:,L]>=2)|(last[6,:,Rt]>=2)
  masks[7]=((t+ix0)%10==0)
  calls+=masks[6:8].float().mean((1,2))
  f=flow(St,x,a)
  f[masks]=flow(T,x[masks],a[masks])
  q,last,c=step(a,q,f[...,0],f[...,1]);C+=c/n;Q+=q/n
 np.savez_compressed(P/f'probe_{group0}_{sd}_{load}.npz',u=(1-C).numpy(),q=Q.numpy(),calls=calls.numpy()/n,scale=scale.numpy())
run()

