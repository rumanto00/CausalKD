"""Second ns-3 test: value of the teacher by label source; values parsed from the output of the locked analysis (data/ns3_teacher/RESULT.txt)."""
import re,os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"fig_results.py")).read(); exec(src[:src.index("# 1b.")])
R={}
for l in open(os.path.join(DATA,"ns3_teacher","RESULT.txt")):
    if l.startswith("=="): e=l.split()[1].strip(":"); continue
    m=re.match(r"(\S+)\s+([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]",l)
    if m: R[e,m[1]]=[float(m[i]) for i in(2,3,4)]
G=[("Every MCS\nlabeled",["full.T128","full.S8"]),("Random\ntrials",["rnd.T128","rnd.S8","rnd.N8L"]),("OLLA log",["log.T128","log.S8","log.N8L"])]
ST={"T128":("Teacher (128 units)",BLACK,"^"),"S8":("Student (8 units)",BLUE,"o"),"N8L":("8 units, no teacher, 4$\\times$ longer training",PURPLE,"v")}
f,ax=plt.subplots(1,2,figsize=(3.45,2.25),sharey=True,layout="constrained")
for a,e,t,x in((ax[0],"umi","(a) UMi",(0,17)),(ax[1],"sf","(b) San Francisco",(0,4.4))):
    y=0; T=[]
    for n,A in G:
        y0=y
        for k in A: _,c,m=ST[k.split(".")[1]]; v=R[e,k]; a.errorbar([v[0]],[y],xerr=[[v[0]-v[1]],[v[2]-v[0]]],color=c,marker=m,mfc="white" if m!="^" else c,ms=4,lw=1,capsize=1.5,ls=""); y+=1
        T.append(((y0+y-1)/2,n)); y+=.6
    a.set_xlim(*x); a.set_ylim(y-.6-.3,-.7); a.set_xlabel("Cell throughput gain (%)"); sub(a,t); grid(a,"x"); a.tick_params(axis="y",length=0)
ax[0].set_yticks([q[0] for q in T],[q[1] for q in T]); ax[1].set_xticks([0,1,2,3,4])
from matplotlib.lines import Line2D
f.legend([Line2D([],[],color=c,marker=m,ls="",mfc="white" if m!="^" else c,ms=4) for _,c,m in ST.values()],[v[0] for v in ST.values()],loc="outside upper center",ncols=2,columnspacing=.8,handlelength=.9,handletextpad=.4,fontsize=6.6)
save(f,"res_teacher")
