"""Final test. Refuses to start unless LOCK matches every locked file. Resumable: finished runs and traces are skipped.
  final_run.py traces     ray traces of the two unseen cities (geometry only, before any controller runs)
  final_run.py runs [W]   all controller runs"""
import subprocess,sys,os,json,time,hashlib,fcntl,glob
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H); BIN="/home/claude/ns3/bin8"; N=17; FIRST=11
sha=lambda f: hashlib.sha256(open(f,"rb").read()).hexdigest()
CITY={"sf":"san_francisco","fl":"florence"}
def check():
    for l in open("LOCK"):
        if l.startswith("#") or not l.strip(): continue
        h,f=l.split(None,1); f=f.strip(); assert sha(f)==h,"locked file changed: "+f
def log(f,**k):
    with open(f,"a") as o: o.write(json.dumps(dict(k,end=time.strftime("%F %T")))+"\n"); o.flush(); os.fsync(o.fileno())
def seeds(env):
    if env=="umi": return list(range(FIRST,FIRST+N))
    return sorted(int(d.split("_")[-1]) for d in glob.glob(f"rt/{env}_*"))[:N]
def traces():
    """seeds 11, 12, ...; a seed whose geometry fails (rt.py stops: no site, or a user without any path) is logged and the next number is used"""
    for i in range(2*N+1):                                    # both cities advance together
        for e,c in CITY.items():
            L=[json.loads(l) for l in open("traces.jsonl")] if os.path.exists("traces.jsonl") else []
            done={x["seed"]:x["ok"] for x in L if x["env"]==e}; s=FIRST+i
            if sum(done.values())>=N or s in done: continue
            if sum(not v for v in done.values())>N: print(e,"unusable: more than half of the attempts failed",flush=True); continue
            t=f"tmp/{e}_{s}"; subprocess.run(["rm","-rf",t]); t0=time.time()
            with open(f"tmp/{e}_{s}.log","w") as o: r=subprocess.run([sys.executable,"rt.py",str(s),t,"32","30","52",c],stdout=o,stderr=subprocess.STDOUT)
            T=open(f"tmp/{e}_{s}.log").read(); ok=r.returncode==0 and T.strip().split("\n")[-1].startswith("done")
            geo="no site" in T or "AssertionError" in T
            if not ok and not geo: print("PROGRAM ERROR, seed kept for a repeat:",e,s,T[-300:],flush=True); sys.exit(1)
            if ok: os.replace(t,f"rt/{e}_{s}")
            log("traces.jsonl",env=e,seed=s,ok=ok,code=r.returncode,seconds=round(time.time()-t0),tail=T.strip().split("\n")[-1][-200:]); print(e,s,ok,round(time.time()-t0),flush=True)
def arm(a):
    if a.startswith("olla"): return ["--ctl=olla","--target=%g"%(int(a[4:])/100)]
    k,v=a.split("-"); net={"nd":"n8_nd","logm":"n8_log"}.get(k,"n7_student"); w=[f"--net=nets/{net}.net"]
    return w+({"own":["--ctl=own"],"bler":["--ctl=bler","--target=%g"%(int(v)/100)]}.get(k) or ["--ctl=ckd","--price=%g"%(int(v)/100)]+(["--lo=-6","--hi=1"] if k=="logm" else []))
ARMS=lambda e:["olla10","ckd-140","olla15" if e=="umi" else "olla07","bler-10","bler-20","logm-140","own-0","nd-140","ckd-180"]
exe=lambda a: BIN+("/ns3.44-ckd-mask-optimized" if a.startswith("logm") else "/ns3.44-ckd-cell-optimized")
def name(e,s,a): return f"{e}_U32_s{0 if a=='olla10' else 50}_seed{s}_{a}"
def valid(f):
    try: L=[l.split() for l in open(f) if l.strip()]; return len(L)==32 and all(len(l)==11 for l in L)
    except OSError: return False
def runs(W):
    J=[(e,s[i],a) for i in range(N) for e in("umi","sf","fl") for s in [seeds(e)] if i<len(s) for a in ARMS(e)]; print("runs in the plan",len(J),flush=True)
    J=[j for j in J if not valid("raw/"+name(*j))]; print("to do",len(J),flush=True); R=[]; fails={}; env=dict(os.environ,LD_LIBRARY_PATH=BIN+"/lib")
    while J or R:
        while J and len(R)<W:
            e,s,a=j=J.pop(0); t="tmp/"+name(*j); c=["--U=32",f"--seed={s}","--simT=2.2",f"--out={t}"]+arm(a)+([] if a=="olla10" else ["--share=2"])+(["--radius=250"] if e=="umi" else ["--nf=22",f"--traces=rt/{e}_{s}/"])
            R.append((subprocess.Popen([exe(a)]+c,env=env,stdout=subprocess.DEVNULL,stderr=open(t+".err","w")),j,t,c,time.time()))
        time.sleep(.2)
        for r in list(R):
            p,j,t,c,t0=r
            if p.poll() is None: continue
            R.remove(r); ok=p.returncode==0 and valid(t)
            if ok:
                os.replace(t,"raw/"+name(*j))
                for x in(".err",".link",".tab",".gap"):
                    if os.path.exists(t+x): os.remove(t+x)
            log("runs.jsonl",run=name(*j),ok=ok,code=p.returncode,seconds=round(time.time()-t0,1),args=c)
            if not ok:
                fails[j]=fails.get(j,0)+1; print("FAILED",name(*j),p.returncode,"attempt",fails[j],flush=True)
                if fails[j]<3: J.append(j)                    # same seed again, never another one
    print("done",flush=True)
if __name__=="__main__":
    lk=open("run.lock","w"); fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB); check(); print("lock verified",flush=True)
    traces() if sys.argv[1]=="traces" else runs(int(sys.argv[2]) if len(sys.argv)>2 else 2)
