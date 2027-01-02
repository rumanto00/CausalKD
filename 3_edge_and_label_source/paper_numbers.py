"""Recomputes headline numbers of the manuscript from the archived records. Needs NumPy only.
python paper_numbers.py            all checks must pass
python paper_numbers.py --selftest every expected value is shifted; all checks must fail"""
import json,re,shutil,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; SELF="--selftest" in sys.argv; n=[0,0]
def ok(name,got,paper,dec):
    if SELF: paper=paper+3*10**-dec
    good=bool(abs(got-paper)<=.5*10**-dec+1e-9); n[good]+=1; print("%-4s %-58s computed %.6g  paper %.*f"%("ok" if good else "FAIL",name,got,dec,paper))
J=lambda f:json.loads((P/f).read_text())
# Table S3: label source in the cell
L=[J(f"cell_ablation/test_ablation3/s{s}.json") for s in range(51,56)]; t=(P/"cell_ablation/test_ablation3/ci.txt").read_text(); C=eval(re.search(r"cell per seed (\{.*\})",t)[1],{"__builtins__":{}})
for a,lo,hi in(("eps02_explore",.034,.056),("eps02_big",-.195,-.004),("eps20_log",.059,.083),("ckd",.045,.068)): ok("Table S3 min "+a,min(C[a]),lo,3); ok("Table S3 max "+a,max(C[a]),hi,3)
# Table S4 and Section VI-C: CESNET, three seeds
E=J("cesnet/eval.json"); g=lambda p,l:np.array([np.array(r["node"]).mean(1) for r in E if r["policy"]==p and r["load"]==l])
for l,a,b,c in((2.5,-.0041,.0042,-.0054),(3.,-.0253,.0319,-.0296),(3.5,-.1298,.1459,-.1392)):
    ok(f"Table S4 CKD-rule load {l}",g("kd_total",l).mean(),a,4); ok(f"Table S4 L_g load {l}",(g("teacher_total",l)-g("kd_total",l)).mean(),b,4); ok(f"Table S4 CKD-own load {l}",(g("kd_total",l)-g("kd_own",l)).mean(),c,4)
m=(g("teacher_total",3.5)-g("kd_total",3.5)).mean(0); ok("share of the gap in four rings, load 3.5 (%)",100*np.sort(m)[-4:].sum()/m.sum(),98,0)
# Fig. S2: intervention minus log model
for k,v in((1,(.0430,.2433,1.7632)),(3,(6.7498,24.3147,50.0616))):
    D=J(f"cesnet_label_source/capfix_20261224/logs/htest/eval_g{k}.json"); h=lambda p,l:np.mean([np.mean(r["node"]) for r in D if r["policy"]==p and r["load"]==l])
    for l,x in zip((2.5,3.,3.5),v): ok(f"Fig. S2 {'mild' if k==1 else 'strong'} load {l}",h("kd_int",l)-h("kd_wm_rule@1",l),x,4)
# Table S6: exploratory ablation
A=[r for s in(14,15,16) for r in J(f"congestion_loss/explore_cesnet_3seed/out/ablation_s{s}.json")["results"] if r["load"]==3.5]
for a,u,w in(("teacher_total_locked",.0161,31.3),("kd_total_locked",-.1298,49.),("baseline_kd",-.0462,38.),("cong_flow_only",.0009,35.7),("cong_queue_only",.0145,38.7),("cong_full",.0207,15.)):
    ok("Table S6 utility "+a,np.mean([r["dutil_mean"] for r in A if r["arm"]==a]),u,4); ok("Table S6 harmed "+a,np.mean([r["harmed"] for r in A if r["arm"]==a]),w,1)
# Table S7: preregistered ten-seed test, intervals included
T=P/"congestion_loss/prereg_cesnet_10seed"
with tempfile.TemporaryDirectory() as d:
    shutil.copytree(T/"out",Path(d)/"out",ignore=shutil.ignore_patterns("*.pt","analysis.*")); o=subprocess.check_output([sys.executable,str(T/"analyze.py"),str(Path(d)/"out"),"--nosites"],text=True)
new=[x for x in o.splitlines() if x.strip()]; old=[x for x in (T/"out/analysis.txt").read_text().splitlines() if x.strip() and not x.startswith("without")]
if SELF: old[1]=old[1].replace("0.0274","0.0275")
same=new==old; n[same]+=1; print("ok  " if same else "FAIL","Table S7: full analysis output equals the archived output")
Q=[x for x in new if x.startswith("load 3.5")]; ok("Table S7 set A weighted-ordinary",float(re.search(r"cw-ord ([+-][\d.]+)",Q[0])[1]),.0274,4); ok("Table S7 set A weighted-rule",float(re.search(r"cw-rule ([+-][\d.]+)",Q[0])[1]),.0183,4)
# Section VII-A: inference time
raw=(P/"inference_c/raw.txt").read_text(); q=lambda net:np.median([float(x) for x in re.findall(r"TIME %s\.bin batch 1 median_ns (\d+)"%net,raw)])/1000
for a,x in(("cell_student",.09),("cell_teacher",.79),("edge_student",.13),("edge_teacher",.82)): ok("C time, us, "+a,q(a),x,2)
z=(P/"inference_c/torch_batch.txt").read_text(); w=lambda net:float(re.search(r"TORCH %s 512 median_ns ([\d.]+)"%net,z)[1]); ok("PyTorch 512 cell decisions, teacher/student",w("cell_teacher")/w("cell_student"),12,0)
N=np.concatenate([np.load(P/f"out{s}.npz")["ns"].reshape(3,-1) for s in(14,15,16)],1); ok("PyTorch single call, student, us",np.median(N[0])/1000,13.72,2); ok("PyTorch single call, teacher, us",np.median(N[1])/1000,14.41,2)
print("\npassed %d, failed %d"%(n[1],n[0])); 
if SELF: print("SELFTEST","ok: every check can fail" if n[1]==0 else "PROBLEM: some checks cannot fail"); sys.exit(n[1]!=0)
sys.exit(n[0]!=0)
