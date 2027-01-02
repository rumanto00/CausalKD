"""Exploratory interventions. Reuses replay.py's model definitions and inputs."""
from pathlib import Path
exec(Path(__file__).with_name("replay.py").read_text().rsplit("@torch.no_grad()",1)[0])
# learned teacher for selected actions, all policies evaluate their own history
@torch.no_grad()
def run():
 # T,S,gate,3 fixed random masks matched in calls,own student
 old=np.load(P/f'probe_{group0}_{sd}_{load}.npz')
 n=210*D;start=63*D; nh=round(float(old['calls'][0])*n*480)
 # exact count computed from previous float32 mean may differ slightly, recompute exact permutation online
 N=n*480
 rng2=np.random.default_rng(3000+sd)
 perm=torch.zeros((3,N),dtype=torch.bool)
 for i in range(3):perm[i,torch.from_numpy(rng2.choice(N,nh,replace=False))]=True
 perm=perm.reshape(3,n,60,8)
 own=Net((24,24));own.load_state_dict(ck['kd_own'])
 q=torch.zeros(7,60,8);last=A[None,:,:,start-1].expand_as(q)
 C=q.clone();Q=q.clone();calls=0; days=[];day=q.clone()
 for t in range(start,start+n):
  a=A[:,:,t];x=feats(a.expand_as(q),q,last,A[:,:,t-D].expand_as(q),A[:,:,t-7*D].expand_as(q),t%D)
  gate=(q[2]>=1)|(last[2,:,L]>=2)|(last[2,:,Rt]>=2)
  calls+=int(gate.sum())
  masks=torch.cat((gate[None],perm[:,t-start]))
  f=flow(St,x,a);f[0]=flow(T,x[0],a);f[6]=flow(own,x[6],a)
  f[2:6][masks]=flow(T,x[2:6][masks],a.expand(4,60,8)[masks])
  q,last,c=step(a,q,f[...,0],f[...,1]);C+=c/n;Q+=q/n;day+=q/D
  if (t+1)%D==0:days.append(day.mean(2).numpy().copy());day.zero_()
 np.savez_compressed(P/f'match_{group0}_{sd}_{load}.npz',u=(1-C).numpy(),q=Q.numpy(),calls=np.array([calls,nh]),days=np.array(days),ids=ix)
run()

