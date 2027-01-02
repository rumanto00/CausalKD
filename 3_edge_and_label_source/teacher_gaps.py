"""Usage: python teacher_gaps.py /path/to/causalkd_cesnet_fix_20261219/edge/test/eval.json
Uses retained per-site differences from the same reference. No refitting.
"""
import json
import sys
from statistics import mean
from math import isclose
with open(sys.argv[1], encoding='utf8') as src:
    records = json.load(src)
print("load teacher_difference system_gap own_gap student_difference positive_teacher_seeds")
for load in (2.5, 3.0, 3.5):
    rows = []
    for seed in (14, 15, 16):
        def utility(policy):
            r, = (r for r in records if r['net']==f's{seed}.pt' and
                  r['policy']==policy and r['load']==load)
            assert len(r['node'])==60 and all(len(x)==8 for x in r['node'])
            return mean(map(mean, r['node']))
        g, o, s, b = map(utility, ('teacher_total','teacher_own','kd_total','kd_own'))
        row = g-o, g-s, o-b, s-b
        assert isclose(row[0]-row[1]+row[2], row[3], abs_tol=1e-12)
        rows.append(row)
    print(load, *[f'{mean(col):+.6f}' for col in zip(*rows)], sum(r[0]>0 for r in rows))
