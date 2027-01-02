"""Retrospective replay. Run from a new directory adjacent to causalkd_cesnet_fix_20261219, with the original CESNET environment."""
import sys,os,json,pathlib
P=pathlib.Path(__file__).resolve().parent
root=P.parent;sys.path.insert(0,str(root))
sd=int(sys.argv[1]); load=float(sys.argv[2]); group0=sys.argv[3]
sys.argv=['cert','unused','test','unused']
from runtime import Net,feats,step,rule,rings,torch,np,G,D,L,Rt,E
torch.set_num_threads(1)
ids=G[group0]; rs=5679 if group0=='test' else 42137
g=np.random.default_rng(rs)
ix=np.array([g.choice(ids,8,replace=False) for _ in range(60)])
A=rings(ids,60,np.random.default_rng(rs))*load
ck=torch.load(root/f's{sd}.pt',map_location='cpu',weights_only=True)
T=Net((128,128)); St=Net((24,24))
T.load_state_dict(ck['teacher_total']);St.load_state_dict(ck['kd_total'])
def flow(net,x,a):
 o=net(x); v=a*o[...,0];return torch.stack((v*o[...,1],v*(1-o[...,1])),-1)
@torch.no_grad()
def replay():
 # T, S, S on teacher history, gated S, fixed spare-capacity rule
 start=63*D; n=210*D
 q=torch.zeros(5,60,8);last=A[None,:,:,start-1].expand_as(q)
 C=torch.zeros_like(q);stats=[];trace=[]
 for t in range(start,start+n):
  a=A[:,:,t];x=feats(a.expand_as(q),q,last,A[:,:,t-D].expand_as(q),A[:,:,t-7*D].expand_as(q),t%D)
  ft=flow(T,x[0],a); fs=flow(St,x[[0,1,3]],a)
  fb=torch.stack(rule(a,q[3:],last[3:],1.,1.),-1)
  gate=(q[3]>=1)|(last[3,:,L]>=2)|(last[3,:,Rt]>=2)
  f=torch.stack((ft,fs[1],fs[0],torch.where(gate[...,None],fb[0],fs[2]),fb[1]))
  q,last,c=step(a,q,f[...,0],f[...,1]);C+=c/n
  vals=torch.stack(((ft-fs[0]).abs().sum(-1),(ft-fs[1]).abs().sum(-1),gate.float(),a,(a>1).float()))
  if t==start: stats=torch.zeros_like(vals);Q=torch.zeros_like(q);mx=q.clone();day=q.clone()*0
  stats+=vals/n;Q+=q/n;mx=torch.maximum(mx,q);day+=q/D
  if (t+1)%D==0:trace.append(day.mean(2).numpy().copy());day.zero_()
 U=1-C
 if group0=='test':
  rows=json.loads((root/'cesnet/eval.json').read_text())
  def raw(p):return np.array(next(z['node'] for z in rows if z['net']==f's{sd}.pt' and z['load']==load and z['policy']==p))
  err=np.max(np.abs((U[0]-U[1]).numpy()-(raw('teacher_total')-raw('kd_total'))))
 else:err=0.
 np.savez_compressed(P/f'{group0}_{sd}_{load}.npz',u=U.numpy(),q=Q.numpy(),peak=mx.numpy(),diag=stats.numpy(),days=np.array(trace),ids=ix,err=err)
 print('max residual',err,'means',U.mean((1,2)).tolist())
replay()

