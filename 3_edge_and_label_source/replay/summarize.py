import numpy as np,json
out=[]
for g in ['test','dev']:
 for s in [14,15,16]:
  z=np.load(f'match_{g}_{s}_3.5.npz'); b=np.load(f'probe_{g}_{s}_3.5.npz')
  assert np.max(abs(z['u'][:3]-b['u'][[1,0,6]]))<1e-5
  rec=dict(group=g,seed=s,utility=z['u'].mean((1,2)).tolist(),probe=b['u'].mean((1,2)).tolist(),calls=z['calls'].tolist(),harm=int(((z['u'][2]-z['u'][1])<-.002).sum()),worst=float((z['u'][2]-z['u'][1]).min()))
  if g=='test':
   rec["load"]=[]
   for l in (2.5,3.,3.5):
    a=np.load(f'test_{s}_{l}.npz'); d=a['diag']; m=a['ids']==182; f=m.any(1); n=np.roll(m,1,1)|np.roll(m,-1,1)
    assert f.sum()==4 and a['err']<1e-5
    q=a['q'];gap=a['u'][0]-a['u'][1]
    rec['load'].append(dict(load=l,raw_residual=float(a['err']),demand=float(d[3][m].mean()),gap=float(gap.mean()),four_contribution=float(gap[f].sum()/480),near=q[:2,n].mean(1).tolist(),focal=q[:2,m].mean(1).tolist(),error4=d[:2,f].mean((1,2)).tolist(),error56=d[:2,~f].mean((1,2)).tolist(),replay=a['u'].mean((1,2)).tolist()))
   rec["trajectory"]=z['days'][:,:3,f].mean(2).reshape(14,15,3).mean(1).tolist()
  out.append(rec)
print(json.dumps(out,separators=(',',':')))

