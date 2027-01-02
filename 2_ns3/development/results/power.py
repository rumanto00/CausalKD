"""Paired differences of CausalKD (slot price 1.4) to each comparator, their SD between seeds, and the seeds needed. 32 users, half under the arm."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from analyze import rel,R; import numpy as np; from scipy import stats
def need(d,s,pw=.9,al=.05):
    """smallest n for a two-sided paired t test at level al with power pw"""
    if not s>0 or abs(d)<1e-9: return None
    for n in range(3,2000):
        c=stats.t.ppf(1-al/2,n-1); nc=abs(d)/s*np.sqrt(n)
        if 1-stats.nct.cdf(c,n-1,nc)>=pw: return n
    return ">2000"
if __name__=="__main__":
    for e,best in (("munich","olla07"),("umi","olla15")):
        for m,nm in (("cell","cell throughput"),("p5","5th percentile"),("gm","geometric mean")):
            print("==",e,nm,"(points of %, against all-OLLA-10%)"); a=rel(e,32,50,"ckd-140")
            for c in ("olla10",best,"bler-10","bler-20","own-0","logm-140","nd-140"):
                b={s:{m:0.} for s in a} if c=="olla10" else rel(e,32,50,c); S=sorted(set(a)&set(b)); d=np.array([a[s][m]-b[s][m] for s in S]); n=len(d); sd=d.std(ddof=1); up=sd*np.sqrt((n-1)/stats.chi2.ppf(.2,n-1)); h=stats.t.ppf(.975,n-1)*sd/np.sqrt(n)
                print("  vs %-9s n%d diff %+6.2f  sd %5.2f  95%% %+.2f..%+.2f  wins %d/%d  seeds needed: sd %s, cautious sd %.2f -> %s   | %s"%(c,n,d.mean(),sd,d.mean()-h,d.mean()+h,(d>0).sum(),n,need(d.mean(),sd),up,need(d.mean(),up)," ".join("%+.1f"%x for x in d)))
