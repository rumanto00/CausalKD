"""Repeat single runs of the second locked test (need for a teacher) and compare them with the stored result.
  export CKD_NS3=/path/to/siolena            (made by build_ns3.sh)
  python rerun_second.py umi 3 log.S8        pair 3 (0 to 16), the 8-unit student trained on the log
San Francisco: use rerun_repeat.py. The first runs there are withdrawn (see san_francisco_repeat/README.md).
Methods: olla tuned log.T128 log.S16 log.S8 log.N8 log.N16L log.N8L log.BLER20 rnd.T128 rnd.S8 rnd.N8L full.T128 full.S8.   T: teacher, S: student, N: no teacher, L: 160,000 steps."""
import sys,os,json,glob,subprocess,numpy as np
if len(sys.argv)!=4: sys.exit(__doc__)
H=os.path.dirname(os.path.abspath(__file__)); F=H+"/second_test/final"; O=H+"/rerun_out"; os.makedirs(O,exist_ok=True); e,i,m=sys.argv[1:]; n=f"{e}_{i}_{m}"
RUNS={os.path.basename(r["run"]):r["args"] for r in map(json.loads,open(F+"/runs.jsonl")) if r["ok"] and "/sf_" not in "/"+r["run"]}; n in RUNS or sys.exit("not a run of the second test (San Francisco: rerun_repeat.py): "+n)
B=os.environ.get("CKD_NS3") or sys.exit("set CKD_NS3 to the folder made by build_ns3.sh"); x=glob.glob(B+"/build/contrib/nr/examples/ns3*-ckd-explore*") or sys.exit("ckd-explore is not built in "+B); A=[]
seed=41+int(i)
for a in RUNS[n]:
    if a.startswith("--net="): a="--net="+F+"/"+a[6:]
    A.append(a)
t=f"{O}/second_{n}"; w=t+".wd"; os.makedirs(w,exist_ok=True); lib=":".join(B+"/build/"+l for l in("lib","lib64"))
r=subprocess.run([x[0],"--U=32",f"--seed={seed}","--simT=2.2","--out="+t]+A,cwd=w,env=dict(os.environ,LD_LIBRARY_PATH=lib),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
if r.returncode or not os.path.exists(t): sys.exit(n+" FAILED "+r.stderr[-300:])
a,b=np.loadtxt(t),np.loadtxt(F+"/raw/"+n); same=open(t).read()==open(F+"/raw/"+n).read(); d=100*(a[:,2].sum()/b[:,2].sum()-1); print(n,"identical" if same else "cell throughput differs by %+.3f%%"%d); sys.exit(0 if same or abs(d)<1 else 1)
