"""Repeat single San Francisco runs (heights above the ground) and compare them with the stored result.
  export CKD_NS3=/path/to/siolena            (made by build_ns3.sh)
  python rerun_repeat.py 1 301 ckd-140       first test, site 301 to 317
  python rerun_repeat.py 2 3 log.S8          second test, pair 0 to 16 (sites 401 to 417)
Makes the ray traces of the site first with Sionna RT (about ten minutes on three cores). Method names as in rerun.py (without olla15) and rerun_second.py."""
import sys,os,json,glob,subprocess,numpy as np
if len(sys.argv)!=4 or sys.argv[1] not in("1","2"): sys.exit(__doc__)
H=os.path.dirname(os.path.abspath(__file__)); F=H+"/san_francisco_repeat"; O=H+"/rerun_out"; os.makedirs(O,exist_ok=True); t,i,m=sys.argv[1:]
n=f"analysis1/raw/sf_U32_s{0 if m=='olla10' else 50}_seed{i}_{m}" if t=="1" else f"analysis2/raw/sf_{i}_{m}"
RUNS={r["run"]:r["args"] for r in map(json.loads,open(F+"/runs.jsonl")) if r["ok"]}; n in RUNS or sys.exit("not a run of the repeat: "+n)
B=os.environ.get("CKD_NS3") or sys.exit("set CKD_NS3 to the folder made by build_ns3.sh"); p="cell" if t=="1" else "explore"; x=glob.glob(B+f"/build/contrib/nr/examples/ns3*-ckd-{p}*") or sys.exit(f"ckd-{p} is not built in "+B)
s=int(i) if t=="1" else 401+int(i); d=f"{O}/repeat_sf{s}"
if not os.path.exists(d):
    subprocess.run([sys.executable,F+"/rt_terrain.py",str(s),d+".part","32","30","52","san_francisco"],check=True); subprocess.run([sys.executable,F+"/check_site.py",d+".part"],check=True); os.replace(d+".part",d)
o=f"{O}/repeat_{t}_{i}_{m}"; N=F+"/nets/" if t=="1" else H+"/second_test/final/nets/"; A=[]
for a in RUNS[n]:
    if a.startswith("--out="): a="--out="+o
    if a.startswith("--net="): a="--net="+N+os.path.basename(a)
    if a.startswith("--traces="): a="--traces="+d+"/"
    A.append(a)
assert f"--seed={s}" in A; w=o+".wd"; os.makedirs(w,exist_ok=True)
r=subprocess.run([x[0]]+A,cwd=w,env=dict(os.environ,LD_LIBRARY_PATH=":".join(B+"/build/"+l for l in("lib","lib64"))),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
if r.returncode or not os.path.exists(o): sys.exit(n+" FAILED "+r.stderr[-300:])
a,b=np.loadtxt(o),np.loadtxt(F+"/"+n); same=open(o).read()==open(F+"/"+n).read(); c=100*(a[:,2].sum()/b[:,2].sum()-1); print(n,"identical" if same else "cell throughput differs by %+.3f%%"%c); sys.exit(0 if same or abs(c)<1 else 1)
