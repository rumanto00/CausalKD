"""Preregistered analysis. python3 analyze.py OUTDIR [--nosites]"""
import json,sys,math,numpy as np
O=sys.argv[1]; SEEDS=list(range(20,30)); ARMS=dict(ord="baseline_kd",cw="cong_full",own="kd_own_locked",teacher="teacher_total_locked",ord_paper="kd_total_locked"); RS=dict(dev=20261225,test=5679); out={}
def load(g):
    R={s:json.load(open(f"{O}/ablation_{g}_s{s}.json")) for s in SEEDS}
    for s,r in R.items(): assert r["group"]==g and r["seed"]==s and r["ringseed"]==RS[g] and r["initseed"]==20270000+s
    return {(k,l):np.array([[x["node"] for x in R[s]["results"] if x["arm"]==a and x["load"]==l][0] for s in SEEDS]) for k,a in ARMS.items() for l in(2.5,3.0,3.5)}
def boot(x,n=10000):
    """x: seeds x rings. Resample seeds, then rings."""
    r=np.random.default_rng(0); S,K=x.shape; v=np.empty(n)
    for i in range(n): v[i]=x[r.integers(0,S,S)][:,r.integers(0,K,K)].mean()
    return [float(x.mean()),*map(float,np.quantile(v,[.025,.975]))]
def cp(k,n):
    cdf=lambda p,m:sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(m+1))
    def inv(f):
        a,b=0.,1.
        for _ in range(60): m=(a+b)/2; a,b=(m,b) if f(m) else (a,m)
        return a
    return [0. if k==0 else inv(lambda p:1-cdf(p,k-1)<.025),1. if k==n else inv(lambda p:cdf(p,k)>.025)]
def f(v): return "%+.4f [%+.4f, %+.4f]"%tuple(v)
def H(D,l,keep=slice(None)):
    u=lambda k:D[k,l][:,keep].mean(2); h=lambda k:(D[k,l][:,keep]<-.002).sum(2); n=h("ord").shape[1]
    return dict(H1=boot(u("cw")-u("ord")),H2=boot(u("cw")),H3=int((u("cw").mean(1)>0).sum()),H4=[60*z for z in boot((h("cw")-h("ord")).astype(float))],cw_own=boot(u("cw")-u("own")),
        below={k:int((u(k).mean(1)<0).sum()) for k in ARMS},seed={k:u(k).mean(1).round(5).tolist() for k in ARMS},harmed={k:h(k).sum(1).tolist() for k in ARMS},rings=n)
for g in("dev","test"):
    D=load(g); print("\n##","SET A (primary, dev institutions)" if g=="dev" else "SET B (secondary, paper's test institutions)")
    for l in(3.5,3.0,2.5):
        r=out[f"{g}@{l}"]=H(D,l); print(f"load {l}: cw-ord {f(r['H1'])} | cw-rule {f(r['H2'])} | cw above rule {r['H3']}/10 | harmed cw-ord {f(r['H4'])} | cw-own {f(r['cw_own'])}")
        print("   seeds below rule:",{k:(v,[round(z,3) for z in cp(v,10)]) for k,v in r["below"].items()}); print("   per seed",r["seed"]); print("   harmed",r["harmed"])
    if "--nosites" not in sys.argv:
        sys.path.insert(0,"/home/rumanto/simulator/orchestration/cesnet_traffic_20261217"); import os; c=os.getcwd(); os.chdir(sys.path[0]); import ces; S,G=ces.sites(); os.chdir(c)
        q=np.random.default_rng(RS[g]); ids=np.array([q.choice(G[g],8,replace=False) for _ in range(60)])
        for i in G[g]:
            m=3.5*S[int(i)][63*144:273*144].mean()
            if m>1: k=~(ids==i).any(1); r=out[f"{g}@3.5 without {int(i)}"]=H(D,3.5,k); print(f"without institution {int(i)} (demand {m:.2f}, {int((~k).sum())} rings removed): cw-ord {f(r['H1'])}")
p=out["dev@3.5"]; m=dict(H1=p["H1"][1]>0,H2=p["H2"][1]>0,H3=p["H3"]>=9,H4=p["H4"][2]<0); print("\nVERDICT",{k:"MET" if v else "NOT MET" for k,v in m.items()})
b=p["below"]["ord"]; print("OUTCOME","confirmed" if m["H1"] and m["H2"] else "better than ordinary distillation, but not shown to beat the rule" if m["H1"] else "negative result: worse than ordinary distillation" if p["H1"][2]<0 else f"inconclusive: ordinary distillation fell below the rule in only {b}/10 runs" if b<=1 else "negative result: no reliable improvement although ordinary distillation failed")
json.dump(dict(criteria={k:bool(v) for k,v in m.items()},**out),open(O+"/analysis.json","w"),indent=1)
