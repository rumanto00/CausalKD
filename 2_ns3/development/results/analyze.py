"""Paired comparison of the LENA development runs. Unit of replication: seed (one user drop and channel)."""
import glob,re,numpy as np,csv,sys
from math import sqrt
from scipy import stats
R={}
for f in glob.glob("raw/*"):
    m=re.match(r"(\w+)_U(\d+)_s(\d+)_seed(\d+)_(.+)",f.split("/")[-1])
    if m: x=np.loadtxt(f); R[m[1],int(m[2]),int(m[3]),m[5],int(m[4])]=x[np.argsort(x[:,0])]
def met(x): t=x[:,2]/1e3; return dict(cell=t.sum(),p5=np.percentile(t,5),gm=np.exp(np.log(np.maximum(t,1)).mean()))    # kB/s; floor of 1 kB/s in the logarithm
def rel(env,U,sh,arm,ref=None):
    """per seed: change (%) against ref (default: all users on OLLA 10%) in cell throughput, 5th percentile, geometric mean; and what happens to the users left on OLLA"""
    out={}
    for (e,u,q,a,s),x in R.items():
        if (e,u,q,a)!=(env,U,sh,arm): continue
        o=R.get((env,U,0,"olla10",s)); y=o if ref is None else R.get((env,U)+ref+(s,))
        if y is None or o is None: continue
        a1,b=met(x),met(y); d={k:100*(a1[k]/b[k]-1) for k in a1}; k=x[:,1]==1; n=~k
        d["ctl"]=100*(x[k,2].sum()/o[k,2].sum()-1); d["bler"]=100*x[k,6].sum()/x[k,5].sum(); d["min"]=x[:,2].min()/1e3
        if n.any(): r=x[n,2]/np.maximum(o[n,2],1); d.update(oth=100*(x[n,2].sum()/o[n,2].sum()-1),harm=100*(r<.99).mean(),harm10=100*(r<.9).mean(),op5=100*(np.percentile(x[n,2],5)/np.percentile(o[n,2],5)-1))
        out[s]=d
    return out
def ms(o,k): v=np.array([o[s][k] for s in sorted(o) if k in o[s]]); return (v.mean(),v.std(ddof=1) if len(v)>1 else np.nan,len(v)) if len(v) else (np.nan,np.nan,0)
def show(env,U,sh,arm,ref=None):
    o=rel(env,U,sh,arm,ref)
    if o: print("%-6s U%-2d %3d%% %-8s n%d"%(env,U,sh,arm,len(o))+" cell %+.2f (sd %.2f) p5 %+.1f gm %+.2f | on arm %+.1f err %.1f%%"%(*ms(o,"cell")[:2],ms(o,"p5")[0],ms(o,"gm")[0],ms(o,"ctl")[0],ms(o,"bler")[0])+(" | OLLA users %+.1f, p5 %+.1f, worse>1%%: %.0f, worse>10%%: %.0f"%tuple(ms(o,k)[0] for k in ("oth","op5","harm","harm10")) if sh!=100 else "")+"  seeds "+" ".join("%+.1f"%o[s]["cell"] for s in sorted(o)))
if __name__=="__main__":
    K=sorted({k[:4] for k in R if k[2]>0},key=lambda k:(k[0],k[1],k[2],k[3]))
    for k in K: show(*k)
