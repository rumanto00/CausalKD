"""Analysis of the final test, fixed before the first run.  --dev: rehearsal on the development runs (24 pairs of four trainings and six channel seeds)"""
import sys,os,glob,numpy as np; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); DEV="--dev" in sys.argv; R={}
rd=lambda f:(lambda x:x[np.argsort(x[:,0])])(np.loadtxt(f))
if DEV:
    for t in range(4):
        for s in range(1,7):
            for a in["olla","tuned"]+[f"{k}.{n}" for k in("log","rnd") for n in("T128","S16","S8","N8","N16L","N8L")]:
                k=a.split("."); f=f"{H}/../ev/umi_{s}_"+(a if a=="olla" else "olla.15" if a=="tuned" else f"{k[0]}{t}.{k[1]}")
                if os.path.exists(f): R["umi",6*t+s,a]=rd(f)
else:
    for f in glob.glob(H+"/raw/*"): e,i,a=os.path.basename(f).split("_",2); R[e,int(i),a]=rd(f)
def met(e,i,a):
    x,o=R[e,i,a],R[e,i,"olla"]; b,c=np.maximum(x[:,2],1),np.maximum(o[:,2],1); n=x[:,1]!=1; g=lambda v:np.exp(np.log(v).mean()); k=~n if a!="olla" else n|~n
    return [100*(b.sum()/c.sum()-1),100*(g(b)/g(c)-1),100*(np.percentile(b,5)/np.percentile(c,5)-1),100*(b[n].sum()/c[n].sum()-1),100*x[k,6].sum()/x[k,5].sum()]
def ci(v): h=stats.t.ppf(.975,len(v)-1)*v.std(ddof=1)/len(v)**.5; return v.mean(),v.mean()-h,v.mean()+h
F=lambda v:"%+.2f [%+.2f, %+.2f] sd %.2f, above 0 in %d/%d"%(*ci(v),v.std(ddof=1),(v>0).sum(),len(v))
for e in sorted({k[0] for k in R},reverse=True):
    I=sorted({k[1] for k in R if k[0]==e}); A=[a for a in["tuned","log.T128","log.S16","log.S8","log.N8","log.N16L","log.N8L","log.BLER20","rnd.T128","rnd.S16","rnd.S8","rnd.N8L","full.T128","full.S8"] if all((e,i,a) in R for i in I)]
    miss=[(i,a) for i in I for a in A if (e,i,a) not in R]
    if not DEV and (len(I)!=17 or len(A)!=13): print("INCOMPLETE",e,len(I),A); continue
    M={a:np.array([met(e,i,a) for i in I]) for a in A}; c=lambda a:M[a][:,0]; print(f"\n== {e}: {len(I)} pairs; change (%) against all users on OLLA 10%"); print("%-11s %-26s %-26s %-26s %-26s %s"%("method","cell","geometric mean","5th percentile","users left on OLLA","first error %"))
    for a in A: print("%-11s "%a+" ".join("%-26s"%("%+.2f [%+.2f, %+.2f]"%ci(M[a][:,j])) for j in range(4))+" %.1f"%M[a][:,4].mean())
    print("share of the teacher's gain kept (ratio of means)",{a:round(float(c(a).mean()/c(a.split('.')[0]+'.T128').mean()),3) for a in A if "." in a and "T128" not in a})
    D=[("H1 log teacher - tuned OLLA",lambda:c("log.T128")-c("tuned")),("H2 log S8 - 0.85 teacher",lambda:c("log.S8")-.85*c("log.T128")),("H3 log S8 - N8 long",lambda:c("log.S8")-c("log.N8L")),("H4 rnd S8 - N8 long",lambda:c("rnd.S8")-c("rnd.N8L"))]; live=e=="umi"
    for l,f in D:
        v=f(); ok=ci(v)[1]>0; print("%-30s %s %s"%(l,F(v),("MET" if ok else "below 0" if ci(v)[2]<0 else "cannot be concluded") if live else "(descriptive)")); live&=bool(ok)
    for a,b in(("log.T128","log.S8"),("log.T128","log.S16"),("rnd.T128","rnd.S8"),("full.T128","full.S8"),("log.S8","log.N8"),("log.S16","log.N16L"),("log.S8","log.BLER20"),("log.T128","log.BLER20"),("full.T128","rnd.T128"),("rnd.T128","log.T128"),("full.S8","log.S8")):
        if a in A and b in A: print("   %-24s %s"%(a+" - "+b,F(c(a)-c(b))))
