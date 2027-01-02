#!/bin/bash
cd "$(dirname "$0")"; ~/venvs/nexora-ckd-cu128/bin/python export.py || exit 1
gcc -O3 -march=native -ffast-math bench.c -o bench -lm || exit 1
for n in cell_teacher cell_student edge_teacher edge_student; do ./bench $n.bin corrupt | grep -q MISMATCH || { echo "control did not fail: $n"; exit 1; }; done; echo "CONTROL corrupted weights rejected for all four"
for r in 1 2 3 4 5; do for n in cell_teacher cell_student edge_teacher edge_student; do taskset -c 3 ./bench $n.bin || exit 1; done; done > raw.txt
python3 - <<'P'
import re,statistics as s
D={}
for l in open("raw.txt"):
    m=re.match(r"TIME (\w+)\.bin batch (\d+) median_ns (\d+) p99_ns (\d+)",l)
    if m: D.setdefault((m[1],int(m[2])),[]).append((int(m[3]),int(m[4])))
print("%-13s %5s %10s %10s %12s"%("net","batch","median_ns","p99_ns","ns/decision"))
for k,v in D.items(): print("%-13s %5d %10.0f %10.0f %12.1f  repeats %s"%(*k,s.median(a for a,_ in v),s.median(b for _,b in v),s.median(a for a,_ in v)/k[1],[a for a,_ in v]))
for t in("cell","edge"):
    for b in(1,8,64,512): print(t,b,"teacher/student %.1f"%(s.median(a for a,_ in D[t+"_teacher",b])/s.median(a for a,_ in D[t+"_student",b])))
P
