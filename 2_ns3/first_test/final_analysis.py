"""Analysis of the final test, fixed before the first run.  final_analysis.py [--dev]   (--dev: rehearsal on the development data)"""
import sys,os,numpy as np; from scipy import stats
H=os.path.dirname(os.path.abspath(__file__)); DEV="--dev" in sys.argv; D=H+"/../dev8/raw/" if DEV else H+"/raw/"
import glob,re; R={}
for f in glob.glob(D+"*"):
    m=re.match(r"(\w+?)_U32_s(0|50)_seed(\d+)_(.+)",os.path.basename(f))
    if m: x=np.loadtxt(f); R[m[1],m[4],int(m[3])]=x[np.argsort(x[:,0])]
ENV=["umi","munich"] if DEV else ["umi","sf","fl"]; NAME=dict(umi="UMi NLOS",sf="San Francisco",fl="Florence",munich="Munich (development)")
ARMS=lambda e:["ckd-140","olla15" if e=="umi" else "olla07","bler-10","bler-20","logm-140","own-0","nd-140","ckd-180"]
LAB={"ckd-140":"CausalKD 1.4","ckd-180":"CausalKD 1.8 (supplement)","olla15":"OLLA 15%","olla07":"OLLA 7%","bler-10":"BLER 10%","bler-20":"BLER 20%","logm-140":"KD from log, limited","own-0":"Own throughput","nd-140":"No teacher"}
P5=lambda b: np.percentile(b,5); GM=lambda b: np.exp(np.log(np.maximum(b/1e3,1)).mean())
def met(e,a,s):
    x,o=R[e,a,s],R[e,"olla10",s]; b,c=x[:,2],o[:,2]; k=x[:,1]==1; n=~k; r=b[n]/np.maximum(c[n],1)
    return dict(cell=100*(b.sum()/c.sum()-1),gm=100*(GM(b)/GM(c)-1),p5=100*(P5(b)/max(P5(c),1)-1),oth=100*(b[n].sum()/c[n].sum()-1),op5=100*(P5(b[n])/max(P5(c[n]),1)-1),harm=100*(r<.99).mean(),harm10=100*(r<.9).mean(),err=100*x[k,6].sum()/x[k,5].sum(),lost=x[k,9].sum())
def ci(v,l=.95): v=np.asarray(v,float); h=stats.t.ppf(.5+l/2,len(v)-1)*v.std(ddof=1)/len(v)**.5; return v.mean(),v.mean()-h,v.mean()+h
def boot(v): g=np.random.default_rng(2026); v=np.asarray(v); return np.percentile(v[g.integers(0,len(v),(10000,len(v)))].mean(1),[2.5,97.5])
res={}
for e in ENV:
    S=sorted(s for (q,a,s) in R if q==e and a=="olla10" and all((e,b,s) in R for b in ARMS(e)))
    if not DEV and len(S)!=17: print("INCOMPLETE",e,len(S),"seeds: no verdict"); continue
    M={a:{s:met(e,a,s) for s in S} for a in ARMS(e)}; col=lambda a,m: np.array([M[a][s][m] for s in S]); d=lambda b,m="cell": col("ckd-140",m)-col(b,m)
    print(f"\n==== {NAME[e]}: {len(S)} seeds, change (%) against all users on OLLA 10%, mean [95% interval over seeds]")
    print("%-26s %-22s %-22s %-24s %-24s %8s %6s %6s %6s %7s"%("method","cell throughput","geometric mean","5th percentile","users left on OLLA","their p5",">1%",">10%","err%","lost"))
    f=lambda t:"%+.2f [%+.2f, %+.2f]"%t
    for a in ARMS(e): print("%-26s %-22s %-22s %-24s %-24s %+8.1f %6.0f %6.0f %6.1f %7.1f"%(LAB[a],*(f(ci(col(a,m))) for m in("cell","gm","p5","oth")),*(col(a,m).mean() for m in("op5","harm","harm10","err","lost"))))
    print("CausalKD 1.4 minus each comparator, points: mean [95%] (bootstrap 95%) SD, seeds won")
    for b in ARMS(e)[1:]:
        for m,t in(("cell","cell"),("gm","geomean"),("p5","p5"),("oth","OLLA users")): v=d(b,m); print("  vs %-24s %-10s %s (%+.2f, %+.2f) sd %.2f  %d/%d"%(LAB[b],t,f(ci(v)),*boot(v),v.std(ddof=1),(v>0).sum(),len(v)))
    tuned="olla15" if e=="umi" else "olla07"; H1=ci(d(tuned))[1]>0; q=ci(d("bler-20" if e=="umi" else "bler-10")); H2=q[1]>(0 if e=="umi" else -.5)
    say={True:"met",False:"NOT met"}; T=[("H1 above tuned OLLA",H1,ci(d(tuned))),("H2 above BLER 20%" if e=="umi" else "H2 not worse than BLER 10% by 0.5 point",H2,q),("H3 above KD from log",ci(d("logm-140"))[1]>0,ci(d("logm-140"))),("H4 above own throughput",ci(d("own-0"))[1]>0,ci(d("own-0")))]
    live=True
    for t,ok,c in T:
        extra="" if ok or not t.startswith("H2 not") else (" -> worse than BLER 10% by more than 0.5 point" if c[2]<-.5 else " -> cannot be decided")
        print("%-42s %-8s %s%s%s"%(t,say[ok],f(c),extra,"" if live else "   (descriptive: an earlier hypothesis was not met)")); live&=ok
    c=ci(d("nd-140"),.90); H5=c[1]>-1 and c[2]<1; print("%-42s %-8s 90%% %s"%("H5 equal to no teacher within 1 point",say[H5],f(c)))
    o=ci(col("ckd-140","oth")); print("Fairness wording 'does not harm other users' allowed:",o[1]>-1,f(o)); res[e]=H1 and H2; print("WIN" if res[e] else "NO WIN",NAME[e])
if not DEV and len(res)==3:
    u,a,b=res["umi"],res["sf"],res["fl"]; print("\nCLAIM ROW:", "one city wins, one does not: depends on the city" if a!=b else {(1,1):"UMi wins, cities win",(1,0):"UMi wins, cities do not",(0,1):"UMi does not, cities win",(0,0):"neither"}[int(u),int(a)], "| UMi", "wins" if u else "does not win")
