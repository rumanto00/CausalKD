"""Exploratory interventions. Reuses replay.py's model definitions and inputs."""
from pathlib import Path
exec(Path(__file__).with_name("replay.py").read_text().rsplit("@torch.no_grad()",1)[0])
# learned teacher for selected actions, all policies evaluate their own history
@torch.no_grad()
def run():
 # S gated to own student; S gated to own teacher; S gated to T; S only; T only
 n=210*D;start=63*D
 own=Net((24,24));own.load_state_dict(ck['kd_own'])
 ot=Net((128,128));ot.load_state_dict(ck['teacher_own'])
 q=torch.zeros(5,60,8);last=A[None,:,:,start-1].expand_as(q)
 C=q.clone();calls=torch.zeros(3,dtype=torch.int64);costs=torch.zeros(5,3,dtype=torch.float64)
 for t in range(start,start+n):
  a=A[:,:,t];x=feats(a.expand_as(q),q,last,A[:,:,t-D].expand_as(q),A[:,:,t-7*D].expand_as(q),t%D)
  gates=(q[:3]>=1)|(last[:3,:,L]>=2)|(last[:3,:,Rt]>=2)
  calls+=gates.sum((1,2))
  f=flow(St,x,a);f[4]=flow(T,x[4],a)
  for i,net in enumerate([own,ot,T]):
   mask=gates[i]; f[i,mask]=flow(net,x[i,mask],a[mask])
  l,r=f[...,0],f[...,1]
  q,last,c=step(a,q,l,r);C+=c/n
  costs[:,0]+=(((a-l-r)/a)*q*.5).mean((1,2)).double()/n
  costs[:,1]+=(((l*q[...,L]+r*q[...,Rt])/a)*.5).mean((1,2)).double()/n
  costs[:,2]+=(((l+r)/a)*.03).mean((1,2)).double()/n
 np.savez_compressed(P/f'small_{group0}_{sd}_{load}.npz',u=(1-C).numpy(),calls=calls.numpy(),costs=costs.numpy())
run()

