"""Resumable runner for the LENA development runs.  python3 runner.py JOBFILE [WORKERS]
Each line of JOBFILE: ENV U SHARE SEED ARM   (ENV: umi|munich, SHARE: percent of users under ARM, 0 for the all-OLLA-10% reference)
A run writes to tmp/, is checked (one row per user, exit code 0), is moved to raw/ in one step, and is then logged in runs.jsonl.
Stop it at any time and start it again: finished runs are skipped, a cut run starts afresh. Only the development environments and seeds 1-6 are accepted."""
import subprocess,sys,os,json,time,hashlib,fcntl
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H); BIN="/path/to/work/ns3/bin8"
os.makedirs("tmp",exist_ok=True); os.makedirs("raw",exist_ok=True)
sha=lambda f: hashlib.sha256(open(f,"rb").read()).hexdigest()[:16]
def arm(a):
    if a.startswith("olla"): return ["--ctl=olla","--target=%g"%(int(a[4:] or 10)/100)]       # olla07: 7% BLER target
    net={"nd":"n8_nd","log":"n8_log","logm":"n8_log"}.get(a.split("-")[0],"n7_student")      # nd-140: no-teacher student, slot price 1.4
    k,v=a.split("-"); w=[f"--net=nets/{net}.net"]
    return w+({"own":["--ctl=own"],"bler":["--ctl=bler","--target=%g"%(int(v)/100)]}.get(k) or ["--ctl=ckd","--price=%g"%(int(v)/100)]+(["--lo=-6","--hi=1"] if k=="logm" else []))   # logm: only MCS that the log supports (its 5-95% range)
def cmd(env,U,sh,s,a,out):
    c=[f"--U={U}",f"--seed={s}","--simT=2.2",f"--out={out}"]+arm(a)
    if sh!="0": c.append(f"--share={100//int(sh)}")
    c+=["--radius=250"] if env=="umi" else ["--nf=22",f"--traces=rt/m{s}/"]
    return c
def seeds_ok(env,s): return env in("umi","munich") and 1<=int(s)<=6                          # development only
exe=lambda a: BIN+("/ns3.44-ckd-mask-optimized" if a.startswith("logm") else "/ns3.44-ckd-cell-optimized")   # mask: same source plus the --lo/--hi options
name=lambda j:"%s_U%s_s%s_seed%s_%s"%tuple(j)
def valid(f,U):
    try: L=[l.split() for l in open(f) if l.strip()]; return len(L)==int(U) and all(len(l)==11 for l in L)
    except OSError: return False
def main(jobs,W):
    lk=open("runner.lock","w"); fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
    J=[]; seen=set()
    for l in open(jobs):
        j=l.split()
        if not j or j[0]=="#" or tuple(j) in seen: continue
        seen.add(tuple(j)); assert seeds_ok(j[0],j[3]),("not a development run",l)
        if not valid("raw/"+name(j),j[1]): J.append(j)
    print("to do",len(J),flush=True); R=[]; env=dict(os.environ,LD_LIBRARY_PATH=BIN+"/lib")
    while J or R:
        while J and len(R)<W:
            j=J.pop(0); t="tmp/"+name(j); c=cmd(*j,t); R.append((subprocess.Popen([exe(j[4])]+c,env=env,stdout=subprocess.DEVNULL,stderr=open(t+".err","w")),j,t,c,time.time()))
        time.sleep(.2)
        for r in list(R):
            p,j,t,c,t0=r
            if p.poll() is None: continue
            R.remove(r); ok=p.returncode==0 and valid(t,j[1])
            if ok: os.replace(t,"raw/"+name(j))
            for e in(".err",".link",".tab",".gap"):
                if ok and os.path.exists(t+e): os.remove(t+e)
            nt=[x[6:] for x in c if x.startswith("--net=")]
            with open("runs.jsonl","a") as f:
                f.write(json.dumps(dict(run=name(j),ok=ok,code=p.returncode,seconds=round(time.time()-t0,1),args=c,net=sha(nt[0]) if nt else None,binary=sha(exe(j[4])),nrlib=sha(BIN+"/lib/libns3.44-nr-optimized.so"),end=time.strftime("%F %T")))+"\n"); f.flush(); os.fsync(f.fileno())
            if not ok: print("FAILED",name(j),p.returncode,flush=True)
    print("done",flush=True)
if __name__=="__main__": main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 2)
