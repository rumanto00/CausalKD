"""Second development round: four trainings (0-3). Mean over the channel seeds within a training, then over trainings; only seeds finished for all listed arms."""
import glob,os,numpy as np; from scipy import stats
R={}
for f in glob.glob("ev/*_*"):
    b=os.path.basename(f)
    if b.startswith("tmp"): continue
    e,s,a=b.split("_",2); x=np.loadtxt(f); R[e,int(s),a]=x[np.argsort(x[:,0])]
g=lambda e,s,a:100*(R[e,s,a][:,2].sum()/R[e,s,"olla"][:,2].sum()-1)
def ci(v): v=np.asarray(v); h=stats.t.ppf(.975,len(v)-1)*v.std(ddof=1)/len(v)**.5 if len(v)>1 else np.nan; return "%+.2f [%+.2f, %+.2f] sd %.2f n %d"%(v.mean(),v.mean()-h,v.mean()+h,v.std(ddof=1) if len(v)>1 else np.nan,len(v))
N=["T128","S16","N16","N16L","S8","N8","N8L"]
for k in("log","rnd"):
    S=[s for s in range(1,7) if all(("umi",s,f"{k}{t}.{n}") in R for t in range(4) for n in N)]; print("UMi",k,"channel seeds complete",S)
    if not S: continue
    G=np.array([[[g("umi",s,f"{k}{t}.{n}") for n in N] for s in S] for t in range(4)]); print("  gain over OLLA",dict(zip(N,G.mean((0,1)).round(2).tolist())))
    for a,b in(("T128","S16"),("T128","S8"),("S16","N16"),("S16","N16L"),("S8","N8"),("S8","N8L")): d=G[:,:,N.index(a)]-G[:,:,N.index(b)]; print("  %-10s by channel seed %s | each training %s | lowest pair %+.2f"%(a+"-"+b,ci(d.mean(0)),d.mean(1).round(2).tolist(),d.min()))
S=[s for s in range(1,7) if ("umi",s,"olla.15") in R]; print("UMi OLLA 15% on half",ci([g("umi",s,"olla.15") for s in S]) if S else "-")
for k in("full0","log0","rnd0"):
    M=["T128","S32","N32","S16","N16","S8","N8"]; S=[s for s in range(1,7) if all(("munich",s,a) in R for a in["olla"]+[f"{k}.{n}" for n in M])]; print("Munich",k,S)
    if not S: continue
    G={n:np.array([g("munich",s,f"{k}.{n}") for s in S]) for n in M}; print("  gain",{n:round(float(v.mean()),2) for n,v in G.items()}); [print("  %-10s %s"%(a+"-"+b,ci(G[a]-G[b]))) for a,b in(("T128","S32"),("T128","S16"),("T128","S8"),("S32","N32"),("S16","N16"),("S8","N8"))]
