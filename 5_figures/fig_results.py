"""Result figures. Table values come from the supplement (Tables S2-S8, S12); per-user, per-site and per-run values from data/."""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.environ.get("FIG_OUT", os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get("FIG_EXT", "pdf")
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":8,
 "axes.titlesize":8,"axes.labelsize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7,"pdf.fonttype":42,"axes.linewidth":.7,"savefig.dpi":300,
 "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,"legend.frameon":True,"legend.fancybox":False,"legend.edgecolor":"0.3","legend.framealpha":1,
 "patch.linewidth":.6,"legend.borderpad":.3,"legend.labelspacing":.25,"legend.handlelength":2.0,"lines.linewidth":1.2,"lines.markersize":4.5})
DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data")
BLUE,ORANGE,GREEN,GREY,BLACK,PURPLE="#0072B2","#B34700","#1B7837","#6B6B6B","#111111","#7B3294"
M="\u2212"
def save(f,n):
    for a,t in SUB: a.set_xlabel((a.get_xlabel()+"\n" if a.get_xlabel() else "")+t,linespacing=1.5)
    SUB.clear()
    f.savefig(os.path.join(OUT,n+"."+EXT)); plt.close(f)
def ci(a,x,rows,c,m,l,off=0):
    a.errorbar([t+off for t in x],[r[0] for r in rows],yerr=[[r[0]-r[1] for r in rows],[r[2]-r[0] for r in rows]],color=c,marker=m,ms=3.5,lw=1,capsize=2,label=l)
def grid(a,ax="both"): a.grid(axis=ax,color=".75",lw=.5,ls=":"); a.set_axisbelow(True)
SUB=[]
def sub(a,t): SUB.append((a,t))

# 1b. label source in the cell (Table S3); ranges over five seeds, divided by the all-OLLA throughput of 13.3
rows=[("Random part of log",(.034,.056),(0,6),GREY),("Whole log",(-.195,-.004),(120,155),ORANGE),("Log, 20% random",(.059,.083),(22,49),GREY),("Interventions",(.045,.068),(31,82),BLUE)]
f,ax=plt.subplots(1,2,figsize=(3.45,1.55),sharey=True,layout="constrained",gridspec_kw={"width_ratios":[1.25,1]})
for i,r in enumerate(rows):
    for a,v in zip(ax,([t/.133 for t in r[1]],[t/1.6 for t in r[2]])): a.plot(v,[i,i],color=r[3],lw=4.5,solid_capstyle="butt"); a.plot(v,[i,i],color=r[3],ls="",marker="|",ms=7,mew=1)
ax[0].set_yticks(range(4),[r[0] for r in rows]); ax[0].set_ylim(3.6,-.6); ax[0].axvline(0,color="k",lw=.7); ax[0].set_xlim(-1.65,.8); ax[0].set_xticks([-1.5,-1,-.5,0,.5]); ax[1].set_xlim(-3,103); ax[1].set_xticks([0,50,100])
ax[0].set_xlabel("Cell throughput change (%)"); ax[1].set_xlabel("Harmed users (%)")
for a in ax: grid(a)
save(f,"res_labels")

# 2. Milan edge sites (Table S2): utility gain over the rule, backlog tail and harmed sites; five training runs
L=[1.6,1.7,1.8]; C=[2.5,3.0,3.5]
f,ax=plt.subplots(1,3,figsize=(7.16,2.2),layout="constrained")
ST={"rule":("Tuned rule",GREY,"^","--"),"own":("Own-utility student",ORANGE,"s","-."),"direct":("Student without teacher",PURPLE,"v",(0,(4,1,1,1))),"ckd":("CausalKD",BLUE,"o","-")}
G=json.load(open(os.path.join(DATA,"milan_gain.json"))); a=ax[0]
for k,o in(("own",-.006),("direct",0),("ckd",.006)):
    n,c,m,ls=ST[k]; v=G["gain"][k]; a.errorbar([t+o for t in L],[q[0] for q in v],yerr=[[q[0]-q[1] for q in v],[q[2]-q[0] for q in v]],color=c,marker=m,ls=ls,mfc="white",ms=4,capsize=1.5)
a.axhline(0,color=GREY,lw=1,ls="--"); a.set_ylabel("Utility gain over rule"); a.set_ylim(-.001,.017); a.set_yticks([0,.004,.008,.012,.016]); sub(a,"(a) Mean utility")
Y=np.load(os.path.join(DATA,"milan_p95.npz")); a=ax[1]
for k,q in(("rule","rule"),("own","kd_own"),("ckd","kd_total")):
    x=np.sort(Y[q+"_1p8"].ravel()); a.step(np.r_[0,x],np.r_[1,1-np.arange(1,len(x)+1)/len(x)],where="post",color=ST[k][1],ls=ST[k][3])
a.set_yscale("log"); a.set_ylim(1e-3,1); a.set_xlim(0,100); a.set_xlabel("95th-percentile backlog (min)"); a.set_ylabel("CCDF over sites"); sub(a,"(b) Backlog of all sites, load 1.8")
a=ax[2]
for k,o in(("own",-.006),("ckd",.006)):
    n,c,m,ls=ST[k]; v=[[y/8 for y in x] for x in G["harm"][k]]; a.errorbar([t+o for t in L],[np.mean(x) for x in v],yerr=[[np.mean(x)-min(x) for x in v],[max(x)-np.mean(x) for x in v]],color=c,marker=m,ls=ls,mfc="white",ms=4,capsize=2)
a.set_ylim(0,32); a.set_ylabel("Harmed sites (%)"); sub(a,"(c) Harm")
for a in ax: grid(a)
for a in(ax[0],ax[2]): a.set_xticks(L); a.set_xlim(1.56,1.84); a.set_xlabel("Load factor")
from matplotlib.lines import Line2D
f.legend([Line2D([],[],color=c,marker=m if k!="rule" else "",ls=ls,mfc="white",ms=4) for k,(n,c,m,ls) in ST.items()],[v[0] for v in ST.values()],loc="outside upper center",ncols=4,columnspacing=1.3)
save(f,"res_edge")

# 3. what the student keeps: (a) own cell simulator (data/cell_v5/retention.json), (b) CESNET, three seeds (data/cesnet_gain.json)
f,ax=plt.subplots(1,2,figsize=(3.45,2.5),layout="constrained",gridspec_kw={"width_ratios":[1,1.12]})
K=json.load(open(os.path.join(DATA,"cell_v5","retention.json"))); a=ax[0]
rw=[("U4","4 users"),("U8","8 users"),("U16","16 users"),("U32","32 users"),("A1.0","8, all run it"),("U32A1","32, all run it"),("P0.5","$\\phi=0.5$"),("P0.7","$\\phi=0.7$"),("P0.97","$\\phi=0.97$")]
for i,(k,n) in enumerate(rw): v=K[k]; a.plot(v[1:],[i,i],color=BLUE,lw=1); a.plot(v[0],i,"o",color=BLUE,mfc="white",ms=4)
a.axvline(100,color="k",lw=.7,ls="--"); a.set_yticks(range(9),[n for _,n in rw],fontsize=7); a.set_ylim(8.6,-.6); a.set_xlim(78,106); a.set_xticks([80,90,100]); a.set_xlabel("Teacher's gain kept (%)"); sub(a,"(a) Cell"); grid(a)
V=json.load(open(os.path.join(DATA,"cesnet_gain.json"))); a=ax[1]
for k,n,c,m,ls in(("teacher_total","System teacher",BLUE,"^","-"),("kd_total","CausalKD",BLUE,"o","--"),("teacher_own","Own-util. teacher",ORANGE,"D","-"),("kd_own","Own-util. student",ORANGE,"s","--"),("direct_total","No teacher",PURPLE,"v",":")):
    a.plot(C,V[k],color=c,marker=m,ls=ls,mfc=c if ls=="-" else "white",ms=4,label=n)
a.axhline(0,color="k",lw=.7); a.set_yscale("symlog",linthresh=.01,linscale=1); a.set_ylim(-.5,.05); a.set_yticks([-.1,-.01,0,.01],[M+"0.1",M+"0.01","0","0.01"]); a.minorticks_off(); a.set_xticks(C); a.set_xlim(2.35,3.65)
a.set_xlabel("Load factor"); a.set_ylabel("Utility gain over rule",labelpad=1); sub(a,"(b) CESNET"); grid(a)
h,l=a.get_legend_handles_labels(); f.legend(h,l,loc="outside upper center",ncols=3,fontsize=6.6,columnspacing=.8,handlelength=1.9,handletextpad=.4)
save(f,"res_gap")

# 4. repairs at load 3.5 (Tables S5 and S6)
f,ax=plt.subplots(1,3,figsize=(7.16,2.45),layout="constrained",gridspec_kw={"width_ratios":[1.1,1.15,1.1]})
a=ax[0]
for x,y,m,c,n in ((0,.7155,"o",BLUE,"CausalKD student"),(0,.8547,"s",ORANGE,"Own-utility student"),(5.83,.7457,"v",GREY,"Random calls"),(10,.7596,"D",GREY,"Periodic calls"),(5.83,.8612,"*",GREEN,"Congestion switch"),(100,.8614,"P",BLACK,"System teacher")):
    a.plot([x],[y],marker=m,color=c,ls="",ms=7 if m=="*" else 4.5,label=n)
a.set_xscale("symlog",linthresh=1,linscale=.5); a.set_xlim(-.3,220); a.set_xticks([0,1,10,100],["0","1","10","100"]); a.set_ylim(.70,.98); a.set_yticks([.70,.75,.80,.85,.90]); a.set_xlabel("Decisions made by the teacher (%)"); a.set_ylabel("Mean utility"); a.legend(loc="upper center",ncols=2,handlelength=.7,columnspacing=.7,handletextpad=.45,fontsize=6.1,borderpad=.25); sub(a,"(a) Calling the teacher")
q=[("Ord.\n(orig.)",49.0,12.63,54.40),("Ord.\n(rep.)",38.0,9.39,33.59),("Flow\nterm",35.7,7.65,20.73),("Queue\nterm",38.7,5.71,22.51),("Both\nterms",15.0,6.46,19.07),("Teacher",31.3,7.02,18.12)]
a=ax[1]; w=.38
a.bar([i-w/2 for i in range(6)],[r[2] for r in q],w,color=BLUE,edgecolor="k",label="Mean"); a.bar([i+w/2 for i in range(6)],[r[3] for r in q],w,color="white",edgecolor=BLUE,hatch="////",label="95th percentile")
a.set_ylim(0,65); a.set_ylabel("Backlog (min)"); a.legend(loc="upper right",handlelength=1.4); sub(a,"(b) Loss terms, backlog")
a=ax[2]; a.bar(range(6),[r[1]/4.8 for r in q],.6,color=[BLUE,BLUE,GREY,GREY,GREEN,BLACK],edgecolor="k"); a.set_ylim(0,12); a.set_ylabel("Harmed sites (%)"); sub(a,"(c) Loss terms, harm")
for a in ax[1:]: a.set_xticks(range(6),[r[0] for r in q],fontsize=6.8); a.tick_params(axis="x",length=0)
for a in ax: grid(a)
save(f,"res_repair")

# 5. preregistered ten-seed test (Table S7). Gains over the rule: weighted as tabulated; the others by subtraction of tabulated means.
f,ax=plt.subplots(1,4,figsize=(7.16,2.4),layout="constrained")
A={"w":[(.0028,.0022,.0037),(.0093,.0074,.0117),(.0183,.0015,.0270)],"wo":[0,.0009,.0274],"wu":[.0010,.0025,.0094]}
B={"w":[(.0009,0,.0017),(.0067,.0050,.0088),(.0173,.0126,.0234)],"wo":[.0046,.0260,.1111],"wu":[.0008,.0185,.0712]}
for a,D,t in ((ax[0],A,"(a) Set A"),(ax[1],B,"(b) Set B")):
    w0=[r[0] for r in D["w"]]
    ci(a,C,D["w"],GREEN,"D","Weighted"); a.plot(C,[x-y for x,y in zip(w0,D["wo"])],color=BLUE,marker="o",ls="--",mfc="white",label="Ordinary"); a.plot(C,[x-y for x,y in zip(w0,D["wu"])],color=ORANGE,marker="s",ls="-.",mfc="white",label="Own-utility")
    a.axhline(0,color="k",lw=.9); a.set_xlabel("Load factor"); a.set_ylabel("Utility gain over rule"); sub(a,t)
ax[0].set_ylim(-.02,.05); ax[0].legend(loc="upper left"); ax[1].set_ylim(-.11,.04); ax[1].legend(loc="lower left")
a=ax[2]
for v,c,m,ls,l in [([0,11.3,48.6],BLUE,"o","-","Ordinary, A"),([0,5.2,24.8],GREEN,"D","-","Weighted, A"),([8.1,15.9,43.5],BLUE,"o","--","Ordinary, B"),([4.4,4.7,18.6],GREEN,"D","--","Weighted, B")]:
    a.plot(C,[x/4.8 for x in v],color=c,marker=m,ls=ls,mfc=c if ls=="-" else "white",label=l)
a.set_ylim(-.4,17); a.set_xlabel("Load factor"); a.set_ylabel("Harmed sites (%)"); a.legend(loc="upper left"); sub(a,"(c) Harm")
for a in ax[:3]: a.set_xticks(C); a.set_xlim(2.35,3.65)
a=ax[3]; J=json.load(open(os.path.join(DATA,"tenseed.json")))
for i,(k,c,m) in enumerate((("ord",BLUE,"o"),("own",ORANGE,"s"),("cw",GREEN,"D"),("teacher",BLACK,"^"))):
    for st,o,mf in(("A",-.2,c),("B",.2,"white")):
        v=sorted(J[st+"3.5"]["gain"][k]); a.plot(i+o+np.linspace(-.12,.12,10),v,ls="",marker=m,ms=2.8,color=c,mfc=mf,mew=.7)
a.axhline(0,color="k",lw=.9); a.set_yscale("symlog",linthresh=.01,linscale=.7); a.set_ylim(-1,.06); a.set_yticks([-1,-.1,-.01,0,.01],[M+"1",M+"0.1",M+"0.01","0","0.01"]); a.minorticks_off()
a.set_xticks(range(4),["Ordinary","Own-util.","Weighted","Teacher"],fontsize=7,rotation=30,ha="right",rotation_mode="anchor"); a.set_xlim(-.5,3.5); a.set_ylabel("Utility gain over rule"); sub(a,"(d) Each run, load 3.5")
for a in ax: grid(a)
save(f,"res_tenseed")


# 1. shared-cell test, seeds 51-60 (data/cell_v5/analysis_v5.json; per-user logs of seeds 51-53 in data/cell_v5/users.npz)
E=json.load(open(os.path.join(DATA,"cell_v5","analysis_v5.json")))["cond"]; Y=np.load(os.path.join(DATA,"cell_v5","users.npz"))
AR=[("tuned","Tuned OLLA",GREY,"^","--"),("bler15","BLER-target predictor (15%)",PURPLE,"v",(0,(4,1,1,1))),("own","Own-throughput student",ORANGE,"s","-."),("ckd","CausalKD",BLUE,"o","-"),("ckd12","CausalKD, price 1.2",GREEN,"D","-")]
def line(a,cs,x,key,arms):
    for k,n,c,m,ls in arms:
        v=[E[q][k][key] for q in cs]; a.errorbar(x,[t[0] for t in v],yerr=[[t[0]-t[1] for t in v],[t[2]-t[0] for t in v]],color=c,marker=m,ls=ls,mfc="white",ms=4,capsize=1.5,label=n)
f,ax=plt.subplots(1,4,figsize=(7.16,2.4),layout="constrained"); U=["U4","U8","U16","U32"]
line(ax[0],U,range(4),"cell",AR); ax[0].set_ylabel("Cell throughput gain (%)"); sub(ax[0],"(a) Gain")
line(ax[1],U,range(4),"harmed",AR); ax[1].set_ylabel("Harmed OLLA users (%)"); sub(ax[1],"(b) Harm")
for a in ax[:2]: a.set_xticks(range(4),["4","8","16","32"]); a.set_xlabel("Users in the cell")
px=[(.6,"price0.6"),(.8,"price0.8"),(.9,"price0.9"),(1,"ckd"),(1.1,"price1.1"),(1.2,"ckd12"),(1.4,"price1.4"),(1.6,"price1.6")]
a=ax[2]
for u,l,ls,m in(("U32","32 users","-","o"),("U8","8 users","--","s")):
    v=[E[u][k]["cell"] for _,k in px]; a.errorbar([p for p,_ in px],[t[0] for t in v],yerr=[[t[0]-t[1] for t in v],[t[2]-t[0] for t in v]],color=BLUE,marker=m,ls=ls,mfc="white",ms=4,capsize=1.5,label=l)
a.axvline(1,color="k",lw=.7,ls=":"); a.set_ylim(0,2.9); a.set_xlabel("Slot price / measured price"); a.set_ylabel("Cell throughput gain (%)"); a.legend(fontsize=6.4,loc="lower left"); sub(a,"(c) Price")
line(ax[3],["P0.5","P0.7","U8","P0.97"],[.5,.7,.9,.97],"cell",AR); ax[3].set_xticks([.5,.7,.9]); ax[3].set_xlabel("Channel memory $\\phi$"); ax[3].set_ylabel("Cell throughput gain (%)"); sub(ax[3],"(d) Channel")
for a in ax: grid(a)
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc="outside upper center",ncols=5,columnspacing=1.1)
save(f,"res_cell")

f,ax=plt.subplots(1,4,figsize=(7.16,2.45),layout="constrained"); a=ax[0]
pt=[(E["U32"][k]["stu"][0],E["U32"][k]["oth"][0],p) for p,k in px]; a.plot([q[0] for q in pt],[q[1] for q in pt],color=BLUE,marker="o",mfc="white",ms=4,label="CausalKD")
for x,y,p in pt:
    if p in(.6,.8,1,1.2,1.6): a.annotate("%g"%p,(x,y),xytext=(3,3),textcoords="offset points",fontsize=6.5,color=BLUE)
for k,n,c,m,_ in AR[:3]: a.plot(E["U32"][k]["stu"][0],E["U32"][k]["oth"][0],color=c,marker=m,ls="",ms=5)
a.axhline(0,color="k",lw=.7); a.set_xlim(0,8); a.set_ylim(-4,2.6); a.set_xlabel("Users of the controller (%)"); a.set_ylabel("OLLA users (%)"); sub(a,"(a) Mean change")
LG=[("olla","OLLA",GREY,"^","--")]+AR[1:4]; a=ax[1]; b0=Y["U32_olla_thr"]
for k,n,c,m,_ in AR[1:4]:
    d=100*(Y["U32_"+k+"_thr"]/b0-1)
    for col,l in((1,"-"),(0,":")): x=np.sort(d[:,col::2].ravel()); a.plot(x,np.arange(1,len(x)+1)/len(x),color=c,ls=l)
from matplotlib.lines import Line2D
a.legend([Line2D([],[],color="k",ls="-"),Line2D([],[],color="k",ls=":")],["OLLA users","Controller users"],fontsize=6,loc="upper left",handlelength=1.6); a.axvline(0,color="k",lw=.7); a.set_xlim(-10,20); a.set_ylim(0,1.35); a.set_yticks([0,.25,.5,.75,1]); a.set_xlabel("Throughput change (%)"); a.set_ylabel("CDF"); sub(a,"(b) Users")
edges=np.arange(6,26.1,4); w=np.digitize(Y["U32_cen"][:,::2].ravel(),edges)-1; PRT={}
def link(a,num,den,sc):
    for k,n,c,m,ls in LG:
        u=Y["U32_"+k+"_"+num][:,::2].ravel(); v=sum(Y["U32_"+k+"_"+q][:,::2].ravel() for q in den); y=[sc*u[w==i].sum()/v[w==i].sum() for i in range(5)]; PRT[num,k]=np.round(y,3); a.plot((edges[:-1]+edges[1:])/2,y,color=c,marker=m,ls=ls,mfc="white",label=n)
    a.set_xlabel("Mean SINR (dB)"); a.set_xticks([8,12,16,20,24])
link(ax[2],"f1",["new"],1); ax[2].axhline(.1,color="k",lw=.8,ls=":"); ax[2].set_ylabel("First-attempt BLER"); ax[2].set_ylim(0); sub(ax[2],"(c) Block errors")
link(ax[3],"rx",["new","rx"],100); ax[3].set_ylabel("Slots used for HARQ (%)"); ax[3].set_ylim(0); sub(ax[3],"(d) Retransmissions")
for a in ax: grid(a)
hs=[Line2D([],[],color=c,marker=m,ls=ls,mfc="white",ms=4) for _,_,c,m,ls in LG]; f.legend(hs+[Line2D([],[],color=GREY,marker="^",ls="",ms=5)],[x[1] for x in LG]+["Tuned OLLA (a)"],loc="outside upper center",ncols=5,columnspacing=1.1)
print(PRT); save(f,"res_users")

# 7. packet-level cell in ns-3 (data/ns3/summary.json, from the locked final_analysis.py; 17 seeds)
S=json.load(open(os.path.join(DATA,"ns3","summary.json")))
MT=[("ckd-140","CausalKD"),("nd-140","No teacher"),("logm-140","Teacher from OLLA log"),("own-0","Own throughput"),("bler-20","BLER target 20%"),("bler-10","BLER target 10%"),("tuned","Tuned OLLA")]
MK=[("cell","Cell throughput",BLUE,"o",BLUE),("oth","OLLA users beside it",ORANGE,"s","white"),("gm","Geometric mean over users",GREY,"D","white"),("p5","5th percentile over users",GREEN,"^","white")]
f,ax=plt.subplots(1,3,figsize=(7.16,2.4),sharey=True,layout="constrained")
for a,(e,t,xl) in zip(ax,(("umi","(a) UMi, weak signals",(-22,17.5)),("sf","(b) San Francisco",(-8.5,16.5)),("fl","(c) Florence",(-10.5,16)))):
    a.axvline(0,color="k",lw=.7)
    for j,(k,n,c,m,fc) in enumerate(MK):
        for i,(r,_) in enumerate(MT):
            v=S[e][r][k]; y=i+(j-1.5)*.19; a.plot(v[1:],[y,y],color=c,lw=.9); a.plot(v[0],y,marker=m,color=c,mfc=fc,ms=3.6,ls="",label=n if i==0 else None)
    for i in range(1,len(MT)): a.axhline(i-.5,color=".85",lw=.5)
    a.set_xlim(xl); a.set_xlabel("Change from all-OLLA (%)"); sub(a,t); grid(a,"x"); a.tick_params(axis="y",length=0)
    if e=="sf":                                               # one mean lies off the scale: arrow and value
        v=S[e]["own-0"]["p5"]; y=3+1.5*.19; assert v[0]>xl[1]; a.annotate("",(xl[1],y),(xl[1]-2.2,y),arrowprops=dict(arrowstyle="->",color=GREEN,lw=.9)); a.text(xl[1]-.3,y-.13,"%.0f"%v[0],color=GREEN,fontsize=6.8,ha="right",va="bottom")
ax[0].set_yticks(range(len(MT)),[n for _,n in MT]); ax[0].set_ylim(len(MT)-.5,-.5)
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc="outside upper center",ncols=4,columnspacing=1.4)
save(f,"res_ns3")
