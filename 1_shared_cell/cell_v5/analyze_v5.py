"""Scores PREREG_CELL_V5.md. 95% percentile bootstrap, 5000 draws, seeds then cells. Gains in percent of the all-OLLA cell throughput (ratio of means)."""
import json,sys,hashlib,numpy as np
for l in open("LOCK_CELL_V5.sha256"):
    if l[0]!="#": h,f=l.split(); assert hashlib.sha256(open(f,"rb").read()).hexdigest()==h,f
SE=list(range(51,61)); R=[json.load(open(f"v{s}.json")) for s in SE]; g=np.random.default_rng(0); B=5000; n=len(SE)
IS=g.integers(0,n,(B,n)); IC=g.integers(0,100,(B,n,100)); J=(IS[:,:,None],IC)
def arr(c,a,k):
    v=np.array([r[c][a][k] for r in R],float); return v if v.ndim==2 else None
def boot(x): return np.concatenate([x[IS[i:i+250][:,:,None],IC[i:i+250]].mean((1,2)) for i in range(0,B,250)])
def ci(p,b): return [float(p),*map(float,np.quantile(b,[.025,.975]))]
C=[k for k in R[0] if isinstance(R[0][k],dict)]; G={}; H={}; out={"cond":{},"diff":{}}
for c in C:
    out["cond"][c]={}
    for a in R[0][c]:
        e={}
        for k in ("cell","stu","oth"):
            if k=="oth" and c in("A1.0","U32A1"): continue
            x,y=arr(c,a,k),arr(c,a,k+"_abs"); bb=100*boot(x)/boot(y); e[k]=ci(100*x.mean()/y.mean(),bb)
            if k=="cell": G[c,a]=(100*x.mean()/y.mean(),bb)
        if c not in("A1.0","U32A1"): x=100*arr(c,a,"harmed"); H[c,a]=(x.mean(),boot(x)); e["harmed"]=ci(*H[c,a])
        e["bler"]=float(np.mean([r[c][a]["bler"] for r in R])); e["abs"]=float(arr(c,a,"cell_abs").mean()); e["seeds_up"]=int((arr(c,a,"cell").mean(1)>0).sum()); out["cond"][c][a]=e
def d(D,c,a,b,nm): v=ci(D[c,a][0]-D[c,b][0],D[c,a][1]-D[c,b][1]); out["diff"][f"{nm} {c} {a}-{b}"]=v; return v
U3=("U8","U16","U32")
V={"V1":all([d(G,c,"ckd",b,"gain")[1]>0 for c in U3 for b in("tuned","bler10","bler15")]),
"V2":all([d(G,c,"ckd","own","gain")[1]>0 for c in("U16","U32","U32A1")]),
"V3":all([d(H,c,"ckd","own","harm")[2]<0 for c in U3]),
"V4":all([d(G,c,"ckd12","bler15","gain")[1]>0 for c in("U16","U32")]+[d(H,c,"ckd12","bler15","harm")[2]<0 for c in("U16","U32")]),
"V5":all([d(G,c,"ckd","last","gain")[1]>0 for c in U3])}
q=ci(G["U32","ckd"][0]/G["U32","teacher"][0],G["U32","ckd"][1]/G["U32","teacher"][1]); out["retained"]=q; V["V6"]=q[1]>.9
for c in C:
    for b in("own","teacher","bler10","bler15","tuned","last"): f"gain {c} ckd-{b}" in out["diff"] or d(G,c,"ckd",b,"gain")
out["verdict"]=V; json.dump(out,open("analysis_v5.json","w"),indent=1)
F=lambda x:"%+.2f [%+.2f, %+.2f]"%tuple(x)
for c in C:
    print(c,"OLLA %.2f"%out["cond"][c]["olla"]["abs"])
    for a,e in out["cond"][c].items(): print("  %-8s cell %s stu %s oth %s harmed %s BLER %.3f up %d"%(a,F(e["cell"]),F(e["stu"]),F(e["oth"]) if "oth" in e else "-","%.1f [%.1f, %.1f]"%tuple(e["harmed"]) if "harmed" in e else "-",e["bler"],e["seeds_up"]))
for k,v in out["diff"].items(): print(k,F(v))
print("retained",q); print(V)
