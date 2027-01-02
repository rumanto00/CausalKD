import json,numpy as np
out=[]
for g in ('test','dev'):
 for s in (14,15,16):
  z=np.load(f'small_{g}_{s}_3.5.npz'); w=np.load(f'match_{g}_{s}_3.5.npz')
  u=z['u'];v=u.mean((1,2));e=np.max(abs(u[2:]-w['u'][[2,1,0]]))
  out.append(dict(group=g,seed=s,utility=v.tolist(),harm=((u[:3]-u[3])<-.002).sum((1,2)).tolist(),costs=z['costs'].tolist(),residual=float(e),calls=z['calls'].tolist()))
print(json.dumps(out))

