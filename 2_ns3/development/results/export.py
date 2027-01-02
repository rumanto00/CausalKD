import csv,sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from analyze import R,met,rel
import numpy as np
w=csv.writer(open("results_per_run.csv","w")); w.writerow("environment users share_percent arm seed cell_kBps p5_kBps geomean_kBps change_cell change_p5 change_geomean change_olla_users olla_users_worse_1pct olla_users_worse_10pct first_attempt_error_percent".split())
for (e,U,q,a,s),x in sorted(R.items()):
    m=met(x); d=rel(e,U,q,a).get(s,{}) if q else {}; f=lambda k:"" if k not in d else "%.3f"%d[k]
    w.writerow([e,U,q,a,s]+["%.2f"%m[k] for k in("cell","p5","gm")]+[f(k) for k in("cell","p5","gm","oth","harm","harm10","bler")])
