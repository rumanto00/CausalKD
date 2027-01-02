"""Quick check (a few minutes, no training, no ns-3): recompute the published numbers from the stored runs.   python check_all.py [--selftest]
--selftest changes one stored run of each set of ns-3 runs in a scratch copy and shows that the check then fails."""
import os,sys,json,shutil,subprocess,tempfile,hashlib
H=os.path.dirname(os.path.abspath(__file__)); T=tempfile.mkdtemp(); bad=[]; TESTS=[("first_test","FINAL_RESULT.txt","sf_U32_s50_seed12_ckd-140"),("second_test/final","RESULT.txt","umi_3_log.S8"),("san_francisco_repeat/analysis1","../RESULT1.txt","sf_U32_s50_seed305_ckd-140"),("san_francisco_repeat/analysis2","../RESULT2.txt","sf_3_log.S8")]
def sh(d,*c):
    r=subprocess.run([sys.executable,*c],cwd=d,capture_output=True,text=True); return r.returncode,r.stdout,r.stderr
def say(n,ok,why=""): print(("ok      " if ok else "FAILED  ")+n+(" : "+why[-400:] if not ok and why else ""),flush=True); ok or bad.append(n)
def ns3(d,ref):
    if not os.path.isdir(d): return False,"folder is missing"
    c,o,e=sh(d,"final_analysis.py"); return c==0 and o.strip()==open(ref).read().strip(),e or "output differs from "+os.path.basename(ref)
if "--selftest" in sys.argv:
    seen=True
    for i,(t,ref,run) in enumerate(TESTS):
        d=f"{T}/{i}"; shutil.copytree(f"{H}/2_ns3/{t}",d); f=f"{d}/raw/{run}"; L=open(f).read().split("\n"); q=L[0].split(); q[2]=str(float(q[2])*2); L[0]=" ".join(q); open(f,"w").write("\n".join(L))
        n=not ns3(d,f"{H}/2_ns3/{t}/{ref}")[0]; print(t,": one changed run is noticed:",n); seen&=n
    shutil.rmtree(T); sys.exit(0 if seen else 1)
miss=[f for l in open(H+"/SHA256SUMS") for h,f in [l.rstrip("\n").split("  ",1)] if not os.path.exists(H+"/"+f) or hashlib.sha256(open(H+"/"+f,"rb").read()).hexdigest()!=h]
say("checksums of all files",not miss,str(miss[:5]))
for (t,ref,_),n in zip(TESTS,("first ns-3 test: UMi and Florence, with the withdrawn San Francisco runs (Fig. 4, Tables S11 and S12)","second ns-3 test: UMi, with the withdrawn San Francisco runs (Fig. 7, Tables S13 and S14)","San Francisco repeat, first test, 153 runs","San Francisco repeat, second test, 238 runs")): say(n,*ns3(f"{H}/2_ns3/{t}",f"{H}/2_ns3/{t}/{ref}"))
import re                                                     # the figure data must be those of the repeat
S=json.load(open(H+"/5_figures/data/ns3/summary.json"))["sf"]; Z=open(H+"/2_ns3/san_francisco_repeat/RESULT1.txt").read(); L=dict(zip(("ckd-140","tuned","bler-10","bler-20","logm-140","own-0","nd-140","ckd-180"),("CausalKD 1.4 ","OLLA 7%","BLER 10%","BLER 20%","KD from log","Own throughput","No teacher","CausalKD 1.8")))
def row(n): return [float(x) for x in re.findall(r"[+-]\d+\.\d+",next(l for l in Z.split("\n") if l.startswith(n)))]
say("figure data for San Francisco are those of the repeat",all(max(abs(p-q) for p,q in zip([v for m in("cell","gm","p5","oth") for v in S[k][m]],row(n)))<.0051 for k,n in L.items()) and open(H+"/2_ns3/san_francisco_repeat/RESULT2.txt").read().strip() in open(H+"/5_figures/data/ns3_teacher/RESULT.txt").read())
c,o,e=sh(H+"/2_ns3/random_trial_cost","show.py"); say("cost of random trials, 4.1% and 7.1% (Section VI-B, Section S7)",c==0 and "(7, 'within 3, OLLA protected', 0.3) n 3 loss MAC 4.1 (3.9..4.5) UDP 7.1" in o,e)
d=T+"/cell"; shutil.copytree(H+"/1_shared_cell/cell_v5",d); c,o,e=sh(d,"analyze_v5.py")
say("shared cell, ten seeds (Fig. 3, Tables S8 and S9)",c==0 and json.load(open(d+"/analysis_v5.json"))==json.load(open(H+"/1_shared_cell/cell_v5/analysis_v5.json")),e)
d=T+"/edge"; shutil.copytree(H+"/3_edge_and_label_source",d)
c,o,e=sh(d,"check.py"); say("edge and label-source studies: archived statistics",c==0,e)
c,o,e=sh(d,"paper_numbers.py"); say("edge and label-source studies: numbers of the paper",c==0,o+e)
d=T+"/fig"; os.makedirs(d); r=[subprocess.run([sys.executable,f"{H}/5_figures/{p}"],env=dict(os.environ,FIG_OUT=d,FIG_EXT="png"),capture_output=True,text=True) for p in("fig_results.py","fig_teacher.py")]; say("result figures can be drawn",all(x.returncode==0 for x in r) and len(os.listdir(d))==9,"".join(x.stderr for x in r))
shutil.rmtree(T); print("\nall checks passed" if not bad else "\nFAILED: "+", ".join(bad)); sys.exit(bool(bad))
