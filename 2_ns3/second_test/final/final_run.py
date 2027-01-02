"""final_run.py traces | lock | runs     runs refuses to start unless every locked file is unchanged; finished runs are skipped, failed ones repeated with the same seed (three times at most)"""
import sys,os,glob,json,time,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H); B=H+"/../../siolena/build"; EXE=B+"/contrib/nr/examples/ns3.44-ckd-explore-optimized"; N=17
ARMS=["olla","tuned","log.T128","log.S16","log.S8","log.N8","log.N16L","log.N8L","log.BLER20","rnd.T128","rnd.S8","rnd.N8L","full.T128","full.S8"]
sha=lambda f:hashlib.sha256(open(f,"rb").read()).hexdigest()
def sites(): return sorted(int(d[5:]) for d in glob.glob("rt/sf*") )[:N]
def files(): return ["KRITERIA.md","final_train.py","final_run.py","final_analysis.py","../train_np.py","../rt_cpu.py","../../kode/CausalKD_kode_uji/label_dan_latih/rt.py","../full.npz","../nets/log0.window","../nets/rnd0.window",EXE]+sorted(glob.glob(B+"/lib64/*.so"))+sorted(glob.glob("nets/*.net"))+sorted(glob.glob("../log/*.smp")+glob.glob("../rnd/*.smp"))+sorted(f for f in glob.glob("rt/**",recursive=True) if os.path.isfile(f))
def valid(f):
    try: L=[l.split() for l in open(f) if l.strip()]; return len(L)==32 and all(len(l)==11 for l in L)
    except OSError: return False
def go(j):
    e,i,a=j; o=f"raw/{e}_{i}_{a}"
    seed=41+i if e=="umi" else sites()[i]; tr=100+i
    if a=="olla": c=["--ctl=olla","--target=.1"]
    elif a=="tuned": c=["--ctl=olla","--share=2","--target="+(".15" if e=="umi" else ".07")]
    else:
        k,n=a.split("."); c=["--share=2",f"--net=nets/{k}{tr}_{'T128' if n=='BLER20' else n}.net"]+(["--ctl=bler","--target=.2"] if n=="BLER20" else ["--ctl=ckd","--price=1.4"])
        if k!="full": lo,hi=open(f"../nets/{k}0.window").read().split(); c+=[f"--lo={lo}",f"--hi={hi}"]
    c+=["--radius=250"] if e=="umi" else ["--nf=22",f"--traces={H}/rt/sf{seed}/"]
    for r in range(3):
        if valid(o): return
        t=f"tmp/{e}_{i}_{a}"; t0=time.time(); q=subprocess.run(["nice","-n","19",EXE,"--U=32",f"--seed={seed}","--simT=2.2",f"--out={H}/{t}"]+c,capture_output=True); ok=q.returncode==0 and valid(t)
        if ok: os.rename(t,o)
        open("runs.jsonl","a").write(json.dumps(dict(run=o,ok=ok,code=q.returncode,s=round(time.time()-t0),end=time.strftime("%F %T"),args=c))+"\n")
        for x in(".dec",".link",".gap",".tab",".dbg"):
            if os.path.exists(t+x): os.remove(t+x)
w=sys.argv[1]
if w=="traces":
    for s in [*range(41,58),*range(58,80)]:
        if len(sites())>=N: break
        if os.path.exists(f"rt/sf{s}") or os.path.exists(f"tmp/failed{s}"): continue
        q=subprocess.run(["nice","-n","19","taskset","-c","11-13",sys.executable,H+"/../rt_cpu.py",str(s),f"tmp/sf{s}","32","30","52","san_francisco"],capture_output=True,text=True); ok=q.returncode==0
        open("traces.jsonl","a").write(json.dumps(dict(seed=s,ok=ok,tail=(q.stdout+q.stderr)[-250:]))+"\n")
        os.rename(f"tmp/sf{s}",f"rt/sf{s}") if ok else open(f"tmp/failed{s}","w").close()
    print("sites",sites())
elif w=="lock":
    assert not os.path.exists("LOCK") and not os.listdir("raw"); n=glob.glob("nets/*.net"); assert len(n)==17*11 and len(sites())==N,(len(n),sites())
    open("LOCK","w").write("".join(sha(f)+"  "+f+"\n" for f in files())); print("locked",len(files()),"files",time.strftime("%F %T"),"sha256 of LOCK",sha("LOCK"))
else:
    for l in open("LOCK"): h,f=l.rstrip("\n").split("  ",1); assert sha(f)==h,"changed after the lock: "+f
    J=[(e,i,a) for i in range(N) for e in("umi","sf") for a in ARMS]; print("runs",len(J),flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(go,J))
    print("valid",sum(valid(f"raw/{e}_{i}_{a}") for e,i,a in J),"of",len(J))
