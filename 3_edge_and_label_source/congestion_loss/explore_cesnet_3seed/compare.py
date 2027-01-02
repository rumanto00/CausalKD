import json,re,numpy as np
D="/home/rumanto/simulator/orchestration/"; O=D+"causalkd_congestion_loss_cesnet_20261223/"; N=D+"causalkd_congestion_loss_cesnet_s16rerun_20261224/"
J=lambda b,s: json.load(open(b+"out/ablation_s%d.json"%s))
for s in (14,15):
    a={(r["load"],r["arm"]):r for r in J(O,s)["results"]}; b={(r["load"],r["arm"]):r for r in J(N,s)["results"]}
    print("repro s%d rows %d max|node diff| %.3e"%(s,len(a),max(np.abs(np.array(a[k]["node"])-np.array(b[k]["node"])).max() for k in a)))
ln=lambda p:[l.rstrip() for l in open(p) if l.startswith("s16 load")]
x,y=ln(O+"logs/s16.log"),ln(N+"logs/s16.log"); print("s16 log lines old/new",len(x),len(y),"identical",x==y)
for s in (14,15,16): print(s,"anchor max",max(v["abs_diff"] for v in J(N,s)["anchor_check"].values()),"equiv",J(N,s)["run_ops_equiv_maxdiff"])
R=[J(N,s) for s in (14,15,16)]; g=lambda r,l,a:next(x for x in r["results"] if x["load"]==l and x["arm"]==a)
for l in (2.5,3.0,3.5):
  for a in ("teacher_total_locked","kd_total_locked","kd_own_locked","baseline_kd","cong_flow_only","cong_queue_only","cong_full"):
    q=[g(r,l,a) for r in R]; m=lambda k:np.mean([z[k] for z in q])
    print(l,"%-21s"%a,"mean %+.4f"%m("dutil_mean"),["%+.4f"%z["dutil_mean"] for z in q],"harm %.1f"%m("harmed"),[z["harmed"] for z in q],"worst %.3f bl %.2f p95 %.2f"%(m("worst"),m("backlog_mean_minutes"),m("p95_site_mean_minutes")))
b=json.load(open(N+"results.json"))["bootstrap_vs_rule"]; print({k:v for k,v in b["load_3.5"].items()})
def ci(a,c,l):
    d=np.mean([np.array(g(r,l,a)["node"]).mean(1)-np.array(g(r,l,c)["node"]).mean(1) for r in R],0); i=np.random.default_rng(0).integers(0,60,(10000,60)); q=np.quantile(d[i].mean(1),(.025,.975)); return "%+.4f [%+.4f, %+.4f]"%(d.mean(),*q)
for l in (2.5,3.0,3.5): print(l,"full-own",ci("cong_full","kd_own_locked",l),"| full-control",ci("cong_full","baseline_kd",l),"| full-teacher",ci("cong_full","teacher_total_locked",l))
