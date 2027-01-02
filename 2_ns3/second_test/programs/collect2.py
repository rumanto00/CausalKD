"""Training data of the teacher study, development seeds only (UMi NLOS 1000-1079, UMi LOS 1100-1127, Etoile 200-215).
full: 8 users, every MCS evaluated on the same channel; log: 32 users served by OLLA; rnd: the same, and 30% of the new blocks of users use an MCS drawn within 3 of OLLA's, whose loop does not see them
collect.py traces | runs   resumable, three processes at most"""
import subprocess,sys,os,time,json
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H); K=H+"/../kode/CausalKD_kode_uji/label_dan_latih/"; S=H+"/../siolena/build/contrib/nr/examples/"; SP=[3,10,30,60,100]; v=lambda k:SP[k%5]
for d in("rt","full","log","rnd","tmp"): os.makedirs(d,exist_ok=True)
def call(name,c,log):
    t=time.time(); r=subprocess.run(["nice","-n","19"]+c,stdout=open(log,"w"),stderr=subprocess.STDOUT); open("collect.jsonl","a").write(json.dumps(dict(run=name,code=r.returncode,s=round(time.time()-t)))+"\n"); return r.returncode==0
def trace(j):
    k,n=j; d=f"rt/e{k}_{n}"
    if os.path.exists(d): return
    if call(d,["taskset","-c","11-13",sys.executable,H+"/rt_cpu.py",str(k),"tmp/"+d[3:],str(n),str(v(k)),"45" if n==8 else "45","etoile"],f"tmp/{d[3:]}.log"): os.rename("tmp/"+d[3:],d)
def run(j):
    kind,k=j; n=8 if kind=="full" else 32; o=f"{kind}/{k}_{v(k)}"; f=o+(".lab" if kind=="full" else ".smp")
    if os.path.exists(f): return
    e=["--radius=250"] if 1000<=k<1100 else ["--radius=400","--cond=LOS","--nf=22"] if k>=1100 else [f"--traces={H}/rt/e{k}_{n}/","--nf=22"]
    if k<1000 and not os.path.exists(f"rt/e{k}_{n}"): return
    t=f"tmp/{kind}_{k}"; c=[f"--U={n}",f"--seed={k}",f"--speed={v(k)}","--simT=2.2","--ctl=olla",f"--out={H}/{t}"]+e
    c=[S+"ns3.44-ckd-cell-optimized","--mode=label","--every=8","--rtt=5"]+c if kind=="full" else ["./ckd-live","--share=1",f"--live={t}.smp"]+(["--eps=.3","--range=3","--excl=1"] if kind=="rnd" else [])+c
    if call(o,c,t+".txt"):
        for x in([".tab",".lab"] if kind=="full" else [".smp"]): os.rename(t+x,o+x)
        for x in("",".dec",".link",".gap",".dbg",".tab"):
            if os.path.exists(t+x): os.remove(t+x)
        if kind!="full": os.rename(t+".txt",o+".json")
if sys.argv[1]=="traces":
    for j in[(k,n) for n in(8,32) for k in range(200,216)]: trace(j)
else:
    J=[(d,k) for d in("full","rnd","log") for k in[*range(1000,1080),*range(1100,1128),*range(200,216)]]
    with ThreadPoolExecutor(3) as ex: list(ex.map(run,J))
print("done")
