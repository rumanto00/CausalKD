from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
a=[np.load(p/f'out{s}.npz') for s in (14,15,16)]
ids=a[0]['ids']
assert all(np.array_equal(ids,b['ids']) for b in a)
u,c,ns=[np.stack([b[k] for b in a]) for k in ('u','calls','ns')]
assert u.shape==(3,6,120,8) and np.isfinite(u).all()
assert np.array_equal(c[:,2].sum(-1),c[:,5].sum(-1))
print('S T gate local pressure random')
print('utility',u.mean((0,2,3)),'calls%',c.mean((0,2,3))*100/1008)
d=(u[:,2]-u[:,5]).mean((0,2));m=(ids==182).any(1)
print('primary',d.mean(),np.percentile(np.random.default_rng(220127).choice(d,(10000,len(d))).mean(1),[2.5,97.5]),'outside',sum(~m),d[~m].mean())
z=u-u[:,:1]
print('loss counts', (z<-.002).sum((2,3)), 'worst',z.min((2,3)))
print('latencies S T gate',np.percentile(ns,[50,99],axis=(0,2))/1000)
