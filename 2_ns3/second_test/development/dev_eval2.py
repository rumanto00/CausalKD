"""Second development round: four trainings of the live-data networks, longer control, second site. Same runs and window rule as dev_eval.py."""
import subprocess,sys,os
from concurrent.futures import ThreadPoolExecutor
S="../siolena/build/contrib/nr/examples/ns3.44-ckd-explore-optimized"; H=os.getcwd()
def go(j):
    e,s,a=j; o=f"ev/{e}_{s}_{a}"
    if os.path.exists(o): return
    c=["--ctl=olla","--target=%s"%(a[4:] or ".1")]+(["--share=2"] if a!="olla" else [])
    if not a.startswith("olla"):
        k,n=a.split("."); c=["--share=2","--ctl=ckd","--price=1.4",f"--net=nets/{k}_{n}.net"]
        if not k.startswith("full"): lo,hi=open(f"nets/{k}.window").read().split(); c+=[f"--lo={lo}",f"--hi={hi}"]
    c+=["--radius=250"] if e=="umi" else ["--nf=22",f"--traces={H}/rt/m{s}/"]
    t=f"ev/tmp_{e}_{s}_{a}"; r=subprocess.run(["nice","-n","19",S,"--U=32",f"--seed={s}","--simT=2.2",f"--out={H}/{t}"]+c,capture_output=True)
    if r.returncode==0 and os.path.exists(t): os.rename(t,o)
    else: print("FAIL",j,r.stderr[-150:])
    for x in(".dec",".link",".gap",".tab",".dbg"):
        if os.path.exists(t+x): os.remove(t+x)
D=range(1,7); J=[("umi",s,a) for s in D for a in["olla.15","log0.N16L","log0.N8L","rnd0.N16L","rnd0.N8L"]+[f"{k}{t}.{n}" for t in(1,2,3) for k in("log","rnd") for n in("T128","S16","N16","N16L","S8","N8","N8L")]]
J+=[("munich",s,a) for s in D if os.path.exists(f"rt/m{s}") for a in["olla","olla.07"]+[f"{k}.{n}" for k in("full0","log0","rnd0") for n in("T128","S32","N32","S16","N16","S8","N8")]]
print("runs",len(J),flush=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(go,J))
print("done")
