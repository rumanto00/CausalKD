from runtime import *
from time import perf_counter_ns
import platform
torch.set_num_threads(1)
g=np.random.default_rng(220126)
ids=np.array([g.choice(G['test'],8,replace=False) for _ in range(120)])
A=torch.tensor(np.array([[S[int(i)] for i in row] for row in ids]),dtype=torch.float32)*3.5
n=7*D;start=273*D
@torch.no_grad()
def run(seed):
 ck=torch.load(P/f's{seed}.pt',map_location='cpu',weights_only=True)
 T=Net((128,128));St=Net((24,24))
 T.load_state_dict(ck['teacher_total']);St.load_state_dict(ck['kd_total'])
 def sim(random=None):
  k=5 if random is None else 1
  q=torch.zeros(k,120,8); last=A[None,:,:,start-1].expand_as(q)
  cost=q.double(); calls=q.long(); data=[]
  for t in range(start,start+n):
   a=A[:,:,t].expand_as(q)
   x=feats(a,q,last,A[:,:,t-D].expand_as(q),A[:,:,t-7*D].expand_as(q),t%D)
   if k==5:
    mask=torch.stack([q[0]<0,q[1]>=0,(q[2]>=1)|(last[2,:,L]>=2)|(last[2,:,Rt]>=2),q[3]>=1,a[4]+q[4]>=1])
    if len(data)<5:data.append(x[2])
   else:mask=random[t-start][None]
   o=torch.empty((*q.shape,2));o[mask]=T(x[mask]);o[~mask]=St(x[~mask])
   y=a*o[...,0];q,last,c=step(a,q,y*o[...,1],y*(1-o[...,1]))
   cost+=c;calls+=mask
  return 1-cost.numpy()/n,calls.numpy(),data
 u,c,data=sim()
 rng=np.random.default_rng(220200+seed)
 r=torch.zeros(120,n*8,dtype=torch.bool)
 for j,count in enumerate(c[2].sum(1)):r[j,rng.choice(n*8,count,replace=False)]=True
 v,b,_=sim(r.reshape(120,n,8).transpose(0,1))
 assert np.array_equal(b[0].sum(1),c[2].sum(1))
 samples=torch.cat(data).reshape(-1,11)[:4096].unbind()
 def hybrid(x):return (T if x[1]>=1 or x[7]>=2 or x[8]>=2 else St)(x)
 lat=[]
 for fn in [St,T,hybrid]:
  for x in samples[:256]:fn(x)
  times=[]
  for x in samples:
   t=perf_counter_ns();fn(x);times.append(perf_counter_ns()-t)
  lat.append(times)
 np.savez_compressed(P/f'out{seed}.npz',ids=ids,u=np.concatenate([u,v]),calls=np.concatenate([c,b]),ns=lat)
if __name__=='__main__':
 for s in [14,15,16]:run(s)
