"""Panels (a) and (c) of Fig. 1. (a) Sionna RT render of a training site in the Etoile scene (data/overview/base.png, geo.pkl: site, users, three strongest paths per user, camera).
(c) New and repeated transmissions per slot, from the scheduler log of an ns-3 development run (data/overview/slots.json)."""
import os,json,pickle,numpy as np,matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__)); D=os.path.join(H,"data","overview"); OUT=os.environ.get("FIG_OUT",H)
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":7.5,"pdf.fonttype":42,"axes.linewidth":.6,"xtick.direction":"in","ytick.direction":"in"})
from PIL import Image
im=Image.open(D+"/base.png"); bg=Image.new("RGBA",im.size,"white"); bg.alpha_composite(im.convert("RGBA")); W,Hh=im.size
G=pickle.load(open(D+"/geo.pkl","rb")); f=G["LA"]-G["CP"]; f/=np.linalg.norm(f); r=np.cross(f,[0,0,1]); r/=np.linalg.norm(r); u=np.cross(r,f); F=W/2/np.tan(np.radians(G["fov"]/2))
def pr(p): d=np.atleast_2d(p)-G["CP"]; z=d@f; return np.c_[W/2+F*(d@r)/z,Hh/2-F*(d@u)/z]
fig=plt.figure(figsize=(3.07,2.72)); a=fig.add_axes([0,.135,1,.865]); a.imshow(np.asarray(bg.convert("RGB")),interpolation="lanczos")
for i,k,g,P in G["PL"]:
    q=pr(P); a.plot(q[:,0],q[:,1],color="white",lw=1.5 if k==0 else 1.,alpha=.9); a.plot(q[:,0],q[:,1],color="#C8281E" if k==0 else "#F08A24",lw=.8 if k==0 else .5)
t=pr(G["q"][0])[0]; b=pr(G["q"][0]*[1,1,0])[0]; U=pr(G["q"][1:]); a.scatter(U[:,0],U[:,1],s=16,c="#0072B2",edgecolors="white",lw=.6,zorder=5)
a.scatter(*t,s=52,marker="^",c="#111111",edgecolors="white",lw=.7,zorder=6)
box=dict(fc="white",ec="none",pad=1.2,alpha=.92); a.annotate("gNB",t,xytext=(6,6),textcoords="offset points",bbox=box,zorder=7)
for j,i in enumerate(np.argsort(-U[:,0])[:1]): a.annotate("user",U[i],xytext=(5,-10),textcoords="offset points",bbox=box,zorder=7)
a.set_xlim(0,W); a.set_ylim(Hh,0); a.axis("off")
c=fig.add_axes([.42,.085,.40,.028]); lim=json.load(open(D+"/slots.json"))["rss"]; cb=fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(*lim),"viridis"),cax=c,orientation="horizontal"); cb.outline.set_linewidth(.5); cb.set_ticks(lim+[sum(lim)/2]); cb.ax.tick_params(length=2,pad=1.5,labelsize=7)
fig.text(.405,.099,"Received power (dBm)",ha="right",va="center",fontsize=7)
fig.savefig(OUT+"/overview_site.pdf",dpi=400); plt.close(fig)
S=json.load(open(D+"/slots.json"))["slots"]; x=np.arange(1,len(S)+1); N=np.array([s[0] for s in S]); R=np.array([s[1] for s in S])
fig,a=plt.subplots(figsize=(2.75,1.2),layout="constrained")
a.bar(x,N,.86,color="#9CC9E6",edgecolor="k",lw=.4,label="new packets"); a.bar(x,R,.86,bottom=N,color="#F0A040",edgecolor="k",lw=.4,hatch="/////",label="retransmissions")
for i in x:
    for k in range(1,(N+R)[i-1]): a.plot([i-.43,i+.43],[k,k],color="k",lw=.2)
a.set_xlim(.4,len(S)+.6); a.set_ylim(0,12); a.set_yticks([0,4,8,12]); a.set_xticks(x[1::2]); a.set_xlabel("Slot (0.5 ms each)",labelpad=1); a.set_ylabel("Data symbols",labelpad=2); a.tick_params(length=2,pad=2)
h,l=a.get_legend_handles_labels(); fig.legend(h,l,loc="outside upper center",ncols=2,frameon=False,fontsize=7.2,handlelength=1.3,borderpad=0)
fig.savefig(OUT+"/overview_slots.pdf"); print(U.round(),t.round(),N,R)

# (d) one CESNET ring with an overloaded site (data/overview/ring.json): load of each site and mean backlog under teacher and ordinary student
R=json.load(open(D+"/ring.json")); ld=np.array(R["load"]); bt,bs=(np.array(R["backlog_min"][k]) for k in("teacher","student"))
fig=plt.figure(figsize=(2.75,1.36)); a=fig.add_axes([0,.06,.40,.90]); th=np.pi/2-np.arange(8)*np.pi/4+np.pi/2; X,Y=np.cos(th),np.sin(th); cm=matplotlib.cm.YlOrRd; nm=matplotlib.colors.Normalize(0,1.8)
a.plot(np.r_[X,X[0]],np.r_[Y,Y[0]],color=".45",lw=.8,zorder=1); o=int(ld.argmax())
for d in(-1,1):
    j=(o+d)%8; p,q=np.array([X[o],Y[o]]),np.array([X[j],Y[j]]); a.annotate("",xy=p+(q-p)*.72,xytext=p+(q-p)*.26,arrowprops=dict(arrowstyle="-|>",color="#C8281E",lw=1.3,mutation_scale=8),zorder=3)
a.scatter(X,Y,s=95,c=ld,cmap=cm,norm=nm,edgecolors="k",lw=.6,zorder=4)
for i in range(8): a.text(X[i],Y[i]-.02,str(i+1),ha="center",va="center",fontsize=7,zorder=5,color="white" if ld[i]>1.2 else "k")
a.text(0,.06,"load",ha="center",fontsize=7); a.text(0,-.2,"%.2f at site %d"%(ld[o],o+1),ha="center",fontsize=7,color="#C8281E"); a.set_xlim(-1.32,1.32); a.set_ylim(-1.3,1.3); a.set_aspect("equal"); a.axis("off")
b=fig.add_axes([.555,.235,.44,.575]); x=np.arange(1,9); b.bar(x-.2,bt/60,.4,color="#B34700",edgecolor="k",lw=.4,label="teacher"); b.bar(x+.2,bs/60,.4,color="#9CC9E6",edgecolor="k",lw=.4,label="student")
b.set_yticks([0,5,10,15]); b.set_xticks(x); b.set_xlabel("Site",labelpad=1); b.set_ylabel("Mean backlog (h)",labelpad=2); b.tick_params(length=2,pad=2); h,l=b.get_legend_handles_labels(); fig.legend(h,l,loc="upper right",bbox_to_anchor=(1.0,.97),ncols=2,frameon=False,fontsize=7.2,handlelength=1.1,columnspacing=1,borderpad=0)
fig.savefig(OUT+"/overview_ring.pdf")
