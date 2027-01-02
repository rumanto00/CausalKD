"""Repeat single runs of the first locked test and compare them with the stored result.
  export CKD_NS3=/path/to/siolena            (made by build_ns3.sh)
  python rerun.py umi 11 ckd-140             one run (about a minute)
  python rerun.py fl 12 ckd-140              makes the ray traces first with Sionna RT (several minutes)
  python rerun.py all [WORKERS]              all 306 runs on UMi and in Florence
San Francisco: use rerun_repeat.py. The first runs there are withdrawn (see san_francisco_repeat/README.md).
Methods: olla10 olla15 (umi) olla07 (fl) ckd-140 ckd-180 nd-140 logm-140 own-0 bler-10 bler-20.   Output goes to rerun_out/; first_test/raw/ is not touched.
Same arguments as first_test/final_run.py, which is kept unchanged because it is locked and holds the paths of the original machine."""
import sys,os,json,glob,subprocess,numpy as np
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); F=H+"/first_test"; O=H+"/rerun_out"; os.makedirs(O,exist_ok=True)
CITY={"fl":"florence"}
RUNS={r["run"]:r["args"] for r in map(json.loads,open(F+"/runs.jsonl")) if r["ok"] and r["run"][:3]!="sf_"}
def exe():
    B=os.environ.get("CKD_NS3") or sys.exit("set CKD_NS3 to the folder made by build_ns3.sh")
    f=glob.glob(B+"/build/contrib/nr/examples/ns3*-ckd-cell*"); return (f and f[0]) or sys.exit("ckd-cell is not built in "+B),B+"/build/lib"
def trace(e,s):
    d=f"{O}/rt_{e}_{s}"
    if not os.path.exists(d): subprocess.run([sys.executable,F+"/rt.py",str(s),d+".part","32","30","52",CITY[e]],check=True); os.replace(d+".part",d)
    return d+"/"
def one(n):
    x,lib=exe(); e,s=n.split("_")[0],int(n.split("_seed")[1].split("_")[0]); t=f"{O}/{n}"; A=[]
    for a in RUNS[n]:
        if a.startswith("--out="): a="--out="+t
        if a.startswith("--net="): a="--net="+F+"/"+a[6:]
        if a.startswith("--traces="): a="--traces="+trace(e,s)
        A.append(a)
    w=t+".wd"; os.makedirs(w,exist_ok=True); r=subprocess.run([x]+A,cwd=w,env=dict(os.environ,LD_LIBRARY_PATH=lib),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    if r.returncode or not os.path.exists(t): print(n,"FAILED",r.stderr[-300:]); return False
    a,b=np.loadtxt(t),np.loadtxt(F+"/raw/"+n); same=open(t).read()==open(F+"/raw/"+n).read(); d=100*(a[:,2].sum()/b[:,2].sum()-1)
    print(n,"identical" if same else "cell throughput differs by %+.3f%%"%d,flush=True); return same or abs(d)<1
if __name__=="__main__":
    if len(sys.argv)<2: sys.exit(__doc__)
    if sys.argv[1]=="all": L=sorted(RUNS); [trace(e,s) for e,s in sorted({(n.split("_")[0],int(n.split("_seed")[1].split("_")[0])) for n in L if n[:3]!="umi"})]; W=int(sys.argv[2]) if len(sys.argv)>2 else 2
    else: e,s,m=sys.argv[1:4]; L=[f"{e}_U32_s{0 if m=='olla10' else 50}_seed{s}_{m}"]; W=1; L[0] in RUNS or sys.exit("not a run of the first test (San Francisco: rerun_repeat.py): "+L[0])
    with ThreadPoolExecutor(W) as p: ok=list(p.map(one,L))
    print(sum(ok),"of",len(ok),"agree within 1% of cell throughput"); sys.exit(0 if all(ok) else 1)
