"""run.py lock | traces | locktraces | runs     each step checks the locks of the steps before it; finished work is skipped"""
import sys,os,glob,json,time,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H); B=os.path.realpath(H+"/../../siolena/build"); X=B+"/contrib/nr/examples/ns3.44-ckd-%s-optimized"; T=os.path.realpath(H+"/../../teacher/final/nets"); N=17
sha=lambda f:hashlib.sha256(open(f,"rb").read()).hexdigest(); now=lambda:time.strftime("%F %T")
def write(n,F):
    assert not os.path.exists(n),n+" exists"; open(n,"w").write("".join(sha(f)+"  "+f+"\n" for f in F)); print(n,len(F),"files",now(),"sha256",sha(n),flush=True)
def check(n):
    for l in open(n): h,f=l.rstrip("\n").split("  ",1); assert sha(f)==h,"changed after the lock: "+f
def log(f,**k): open(f,"a").write(json.dumps(dict(k,end=now()))+"\n")
first={1:301,2:401}
def sites(t): return sorted(int(os.path.basename(d)[2:]) for d in glob.glob("rt/sf[0-9]*") if int(os.path.basename(d)[2:])//100==first[t]//100)[:N]
def trace(t):
    cores={1:"8-10",2:"11-13"}[t]; bad=0
    for s in range(first[t],first[t]+40):
        if len(sites(t))>=N: break
        if os.path.exists(f"rt/sf{s}"): continue
        if os.path.exists(f"tmp/failed{s}"): bad+=1; continue
        if bad>N: print("test",t,"unusable: more than half of the attempts failed",flush=True); return
        d=f"tmp/sf{s}"; subprocess.run(["rm","-rf",d]); t0=time.time(); P=["nice","-n","19","taskset","-c",cores,sys.executable]
        q=subprocess.run(P+["rt_terrain.py",str(s),d,"32","30","52","san_francisco"],capture_output=True,text=True); o=q.stdout+q.stderr; ok=q.returncode==0
        geo=any(w in o for w in("no site","too few users","leaves the terrain"))
        if ok: q=subprocess.run(P+["check_site.py",d],capture_output=True,text=True); o+=q.stdout+q.stderr; ok=q.returncode==0; geo="AssertionError" in o
        log("traces.jsonl",test=t,seed=s,ok=ok,s=round(time.time()-t0),tail=o[-700:]); print(now(),"site",s,"ok" if ok else "FAILED",round(time.time()-t0),"s",flush=True)
        if ok: os.rename(d,f"rt/sf{s}")
        elif geo: open(f"tmp/failed{s}","w").close(); bad+=1
        else: print("PROGRAM ERROR, stop:",o[-600:],flush=True); os._exit(1)
A1=["olla10","ckd-140","olla07","bler-10","bler-20","logm-140","own-0","nd-140","ckd-180"]
A2=["olla","tuned","log.T128","log.S16","log.S8","log.N8","log.N16L","log.N8L","log.BLER20","rnd.T128","rnd.S8","rnd.N8L","full.T128","full.S8"]
def args(t,i,a):
    if t==1:
        if a.startswith("olla"): return ["--ctl=olla","--target=%g"%(int(a[4:])/100)]+([] if a=="olla10" else ["--share=2"])
        k,v=a.split("-"); return [f"--net={H}/nets/{dict(nd='n8_nd',logm='n8_log').get(k,'n7_student')}.net"]+({"own":["--ctl=own"],"bler":["--ctl=bler","--target=%g"%(int(v)/100)]}.get(k) or ["--ctl=ckd","--price=%g"%(int(v)/100)]+(["--lo=-6","--hi=1"] if k=="logm" else []))+["--share=2"]
    if a=="olla": return ["--ctl=olla","--target=.1"]
    if a=="tuned": return ["--ctl=olla","--share=2","--target=.07"]
    k,n=a.split("."); c=["--share=2",f"--net={T}/{k}{100+i}_{'T128' if n=='BLER20' else n}.net"]+(["--ctl=bler","--target=.2"] if n=="BLER20" else ["--ctl=ckd","--price=1.4"])
    if k!="full": lo,hi=open(f"{T}/../../nets/{k}0.window").read().split(); c+=[f"--lo={lo}",f"--hi={hi}"]
    return c
def name(t,i,a): return f"analysis1/raw/sf_U32_s{0 if a=='olla10' else 50}_seed{sites(1)[i]}_{a}" if t==1 else f"analysis2/raw/sf_{i}_{a}"
def valid(f):
    try: L=[l.split() for l in open(f) if l.strip()]; return len(L)==32 and all(len(l)==11 for l in L)
    except OSError: return False
def go(j):
    t,i,a=j; o=name(*j); S=sites(t)[i]; w=f"{H}/tmp/w_{t}_{i}_{a}"; os.makedirs(w,exist_ok=True); p=w+"/out"
    c=["--U=32",f"--seed={S}","--simT=2.2","--out="+p]+args(t,i,a)+["--nf=22",f"--traces={H}/rt/sf{S}/"]
    for r in range(3):
        if valid(o): return
        t0=time.time(); q=subprocess.run(["nice","-n","19","taskset","-c","8-13",X%("cell" if t==1 else "explore")]+c,cwd=w,capture_output=True); ok=q.returncode==0 and valid(p)
        log("runs.jsonl",run=o,ok=ok,code=q.returncode,s=round(time.time()-t0),args=c)
        if ok: os.replace(p,o); subprocess.run(["rm","-rf",w])
if __name__=="__main__":
    w=sys.argv[1]
    if w=="lock": write("LOCK",["KRITERIA.md","run.py","rt_terrain.py","rt_original.py","check_site.py","analysis1/final_analysis.py","analysis2/final_analysis.py"]+sorted(glob.glob("nets/*.net"))+[X%"cell",X%"explore"]+sorted(glob.glob(B+"/lib64/*.so"))+sorted(glob.glob(T+"/*.net"))+[T+"/../../nets/log0.window",T+"/../../nets/rnd0.window"])
    elif w=="traces":
        check("LOCK")
        with ThreadPoolExecutor(2) as ex: list(ex.map(trace,(1,2)))
        print("sites",sites(1),sites(2),flush=True)
    elif w=="locktraces": check("LOCK"); assert len(sites(1))==len(sites(2))==N; assert not glob.glob("analysis?/raw/sf*"); write("LOCK_TRACES",sorted(f for t in(1,2) for s in sites(t) for f in glob.glob(f"rt/sf{s}/**",recursive=True) if os.path.isfile(f)))
    else:
        check("LOCK"); check("LOCK_TRACES"); J=[(t,i,a) for i in range(N) for t,A in((1,A1),(2,A2)) for a in A]; print(now(),"runs",len(J),flush=True)
        with ThreadPoolExecutor(6) as ex: list(ex.map(go,J))
        v=sum(valid(name(*j)) for j in J); print(now(),"valid",v,"of",len(J),flush=True); sys.exit(v!=len(J))
