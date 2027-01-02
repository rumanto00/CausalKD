import re,numpy as np; from scipy import stats
s=open("show2.py").read(); exec(s[:s.index("N=[")])
rng=np.random.default_rng(1); n=17; q=stats.t.ppf(.975,n-1)
def pw(m,sd,r=20000): x=rng.normal(m,sd,(r,n)); return (x.mean(1)-q*x.std(1,ddof=1)/n**.5>0).mean()
print("per pair (training, channel) : mean, sd over 24 pairs, chance that a 95% interval over 17 new pairs is above 0, and at half the effect")
for k in("log","rnd"):
    P=lambda a:np.array([[g("umi",s,f"{k}{t}.{a}") for s in range(1,7)] for t in range(4)])
    T,S,Q=P("T128"),P("S8"),P("S16")
    for l,d in((k+" T128 above OLLA 15%",T-np.array([g("umi",s,"olla.15") for s in range(1,7)])),(k+" S8 - 0.85 T128",S-.85*T),(k+" S16 - 0.85 T128",Q-.85*T),(k+" S8 - N8L",S-P("N8L")),(k+" S8 - N8",S-P("N8")),(k+" S16 - N16L",Q-P("N16L"))): print("  %-24s %+.2f sd %.2f  power %.2f  half effect %.2f"%(l,d.mean(),d.std(ddof=1),pw(d.mean(),d.std(ddof=1)),pw(d.mean()/2,d.std(ddof=1))))
    m=lambda a:np.mean([[R["umi",s,f"{k}{t}.{a}"][R["umi",s,f"{k}{t}.{a}"][:,1]!=1][:,2].sum()/R["umi",s,"olla"][R["umi",s,f"{k}{t}.{a}"][:,1]!=1][:,2].sum()*100-100 for s in range(1,7)] for t in range(4)])
    print("  users left on OLLA",{a:round(float(m(a)),2) for a in("T128","S16","S8","N8L")},"share kept S16 %.3f S8 %.3f N8L %.3f"%tuple(P(a).mean()/T.mean() for a in("S16","S8","N8L")))
