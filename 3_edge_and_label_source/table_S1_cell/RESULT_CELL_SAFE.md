# Per-user constraint, shared cell: locked result (UNREVIEWED), 18 Dec 2026. Source test_safe/ci.txt
T1 MET: other users harmed 1/0/0 of 160 (ckd 32/72/29, kd_eff 142/143/143).
T2 FAILED: cell change -0.0155 [-0.0293, -0.0018]; seed 12 -0.107 (student users -0.046), others +0.0126/+0.0194/+0.014.
T3 MET: safe1 - kd_eff +0.0559 [0.0356, 0.0754]. Unconstrained ckd stays higher on cell (+0.0807).
Shifted: cell +0.0051 [-0.0067, 0.0170], harmed 2/0/0, safe1 - kd_eff +0.1268.
Reading: in the cell the constraint removes harm to others but costs the cell gain and is unstable across seeds (unlike MEC, where it raised the gain).
