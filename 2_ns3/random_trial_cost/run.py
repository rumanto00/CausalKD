"""Cost of random MCS trials while serving users: OLLA 10% in all 32 users, UMi without line of sight, development seeds only."""
import subprocess,json,os,itertools,sys
from concurrent.futures import ThreadPoolExecutor
C=[("base",0,0,0)]+[("uniform",e,0,0) for e in(.01,.03,.1,.3)]+[("uniform, OLLA protected",e,0,1) for e in(.01,.1,.3)]+[("within 3, OLLA protected",e,3,1) for e in(.1,.3,1.)]
def go(j):
    nf,s,(n,e,r,x)=j; f=f"runs/{nf}_{s}_{e}_{r}_{x}.json"
    if os.path.exists(f): return
    p=subprocess.run(["./ckd-explore","--U=32",f"--seed={s}","--radius=250","--simT=1.6",f"--nf={nf}",f"--eps={e}",f"--range={r}",f"--excl={x}",f"--offered={150e6 if nf==7 else 60e6}",f"--out=runs/o_{nf}_{s}_{e}_{r}_{x}"],capture_output=True,text=True)
    l=[y for y in p.stdout.split("\n") if y.startswith('{"mac"')]; d=json.loads(l[0]) if l else {"error":p.stderr[-200:]}; d.update(nf=nf,seed=s,name=n,eps=e,range=r,excl=x); json.dump(d,open(f,"w"))
if __name__=="__main__":
    os.makedirs("runs",exist_ok=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(go,itertools.product((7,22),(1,2,3),C)))
    print("done")
