"""Gate: seed 14 on the paper's rings must equal the 24 Dec result exactly. Control: two different arms must not compare equal."""
import json,sys,numpy as np
O=json.load(open("/home/rumanto/simulator/orchestration/causalkd_congestion_loss_cesnet_s16rerun_20261224/out/ablation_s14.json"))["results"]; N=json.load(open("out/ablation_test_s14.json"))["results"]
g=lambda R,a,l:np.array([r["node"] for r in R if r["arm"]==a and r["load"]==l][0]); M=0.
for a in("baseline_kd","cong_full","teacher_total_locked","kd_total_locked","kd_own_locked"):
    for l in(2.5,3.0,3.5): d=float(abs(g(O,a,l)-g(N,a,l)).max()); M=max(M,d); print(a,l,"max node difference",d)
c=float(abs(g(O,"baseline_kd",3.5)-g(N,"cong_full",3.5)).max()); assert c>0,"control failed: different arms compare equal"
print("control difference",c); print("REPRODUCED" if M==0 else "NOT REPRODUCED %g"%M); sys.exit(M!=0)
