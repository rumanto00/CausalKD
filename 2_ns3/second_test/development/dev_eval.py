"""Development runs, UMi without line of sight, 32 users, half controlled, seeds 1-6. Networks from live data stay inside the window of MCS that their data cover (0.5-99.5%); 'free' lifts that limit."""
import subprocess,sys,os
from concurrent.futures import ThreadPoolExecutor
S="../siolena/build/contrib/nr/examples/ns3.44-ckd-explore-optimized"; os.makedirs("ev",exist_ok=True); H=os.getcwd()
def go(j):
    s,a=j; o=f"ev/umi_{s}_{a}"
    if os.path.exists(o): return
    c=["--ctl=olla","--target=.1"]
    if a!="olla":
        k,n,*w=a.split("."); c=["--share=2","--ctl=ckd","--price=1.4",f"--net=nets/{k}_{n}.net"]
        if not k.startswith("full") and not w: lo,hi=open(f"nets/{k}.window").read().split(); c+=[f"--lo={lo}",f"--hi={hi}"]
    t=f"ev/tmp_{s}_{a}"; r=subprocess.run(["nice","-n","19",S,"--U=32",f"--seed={s}","--radius=250","--simT=2.2",f"--out={H}/{t}"]+c,capture_output=True)
    if r.returncode==0 and os.path.exists(t): os.rename(t,o)
    else: print("FAIL",j,r.stderr[-200:])
    for x in(".dec",".link",".gap",".tab",".dbg"):
        if os.path.exists(t+x): os.remove(t+x)
N=["T128","S32","N32","S16","N16","S8","N8"]; A=["olla"]+[f"{k}.{n}" for k in("full0","rnd0","log0") for n in N]+["rnd0.T128.free","log0.T128.free"]
with ThreadPoolExecutor(3) as ex: list(ex.map(go,[(s,a) for s in range(1,7) for a in A]))
print("done",len(A))
