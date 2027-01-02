"""Applies ATURAN_HARGA_SLOT.md. Development seeds 1-6, 32 users, half under the arm."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from analyze import rel,ms,show; import numpy as np; from scipy import stats
P=["ckd-140","ckd-180","ckd-220","ckd-260"]; B=["bler-10","bler-15","bler-20"]
D={(e,a):rel(e,32,50,a) for e in("umi","munich") for a in P+B}
for k,d in D.items(): assert sorted(d)==[1,2,3,4,5,6],(k,sorted(d))
for e in("umi","munich"):
    for a in P+B: show(e,32,50,a)
def df(e,a,b,m): v=np.array([D[e,a][s][m]-D[e,b][s][m] for s in range(1,7)]); h=stats.t.ppf(.975,5)*v.std(ddof=1)/6**.5; return v.mean(),v.mean()-h,v.mean()+h,v.std(ddof=1)
best=max(B,key=lambda b:ms(D["umi",b],"cell")[0]); print("best BLER rule in UMi by cell throughput:",best); win=[]
for p in P:
    ok=True
    for b in sorted({best,"bler-20"}):
        c,g,o,q=(df("umi",p,b,m) for m in("cell","gm","oth","p5")); t=(c[1]>0,g[0]>=0,o[0]>=0); ok&=all(t)
        print("UMi %s vs %s: cell %+.2f [%+.2f, %+.2f] %s | geomean %+.2f [%+.2f, %+.2f] %s | OLLA users %+.2f [%+.2f, %+.2f] %s | p5 %+.1f [%+.1f, %+.1f]"%(p,b,*c[:3],t[0],*g[:3],t[1],*o[:3],t[2],*q[:3]))
    for b in B: c,g,o,q=(df("munich",p,b,m) for m in("cell","gm","oth","p5")); print("  Munich %s vs %s: cell %+.2f [%+.2f, %+.2f] sd %.2f | geomean %+.2f | OLLA users %+.2f | p5 %+.1f"%(p,b,*c,g[0],o[0],q[0]))
    ok&=df("munich",p,"bler-10","cell")[0]>=-.5; print("  =>",p,"PASSES" if ok else "fails"); win+=[p] if ok else []
print("CHOSEN:",max(win,key=lambda p:ms(D["umi",p],"cell")[0]) if win else "ckd-140 (none passes)")
