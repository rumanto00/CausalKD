"""Offline training for the LENA study. Usage: train.py LABDIR OUTPREFIX SEED"""
import sys,glob,numpy as np,torch,torch.nn as nn,time
lab,pre,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]); torch.set_num_threads(2); torch.manual_seed(seed); g=np.random.default_rng(seed); t0=time.time()
F=sorted(glob.glob(lab+"/*.lab")); T=open(F[0][:-4]+".tab").read().split(); NM=(len(T)-16)//2; tbs=np.array(T[0:2*NM:2],float); thr=np.array(T[1:2*NM:2],float); cq=np.array(T[2*NM:],float)
X,E,GR=[],[],[]
def states(c,lt,Eu):
    """c: list of (slot,cqi) received at the scheduler; lt: data slots with labels. Reports are thinned to the service gap of a cell with U users."""
    U=np.exp(g.uniform(np.log(8),np.log(40))); P=max(U/10.8,1); out={}; nxt=0; n=0; r1=r2=m=0.; v=4.; d=2.; tl=0; j=0; lt=sorted(lt); k=0; co=0.; sh=g.uniform(-3,2.5)
    for t,q in c+[(10**9,0)]:
        while k<len(lt) and lt[k]-2<t:              # decision is taken two slots before the data slot
            if n>=5: out[lt[k]]=[(r1-12)/10,np.log1p(max(lt[k]-2-tl,0))/3,(m-12)/10,1/np.sqrt(min(n,100)),np.sqrt(v)/4,d/3,(r1-r2)/5,co/5]
            if n:
                e=Eu[lt[k]]; a=np.where(thr<=r1+co-sh)[0]; a=a[-1] if len(a) else 0
                for _ in range(max(1,int(8/P+g.random()))): co=min(max(co-.4*((g.random()<e[4*a])-1/(1+np.exp((r1+co-thr[a])/1.5))),-10),15)   # same update as in the cell
            k+=1
        if t<nxt or t==10**9: continue
        r=cq[min(q,15)]
        if n: d=.95*d+.05*abs(r-r1); v=.98*v+.02*(r-m)**2
        r2=r1 if n else r; r1=r; n+=1; m+=(r-m)/min(n,100); tl=t; nxt=t+max(1,P+g.normal()*min(1,P/3)) if P>1 else t+1
    return out
for f in F:
    C,L={},{}
    for l in open(f):
        w=l.split()
        if w[0]=="C": C.setdefault(w[1],[]).append((int(w[2]),int(w[3])))
        else: L.setdefault(w[1],{})[int(w[2])]=np.array(w[3:],np.float32)
    for u in L:
        for _ in range(3):
            s=states(sorted(C[u]),L[u].keys(),L[u])
            for t,x in s.items(): X.append(x); E.append(L[u][t]); GR.append(0 if int(f.split('/')[-1].split('_')[0])<1000 and int(f.split('/')[-1].split('_')[0])>=200 else 1 if int(f.split('/')[-1].split('_')[0])<1100 else 2)
X=np.array(X,np.float32); E=np.array(E).reshape(-1,NM,4); N=len(X); c1=np.cumprod(E,2)
B=torch.tensor(tbs*(1-c1[:,:,3])/100,dtype=torch.float32); A=torch.tensor(1+c1[:,:,:3].sum(2),dtype=torch.float32); E1=torch.tensor(E[:,:,0]); X=torch.tensor(X)
hold=torch.tensor(g.random(N)<0); print("states",N,"MCS",NM,round(time.time()-t0),flush=True)
def mlp(h,d,o): return nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o))
def fit(net,loss,it=12000,bs=2048):
    o=torch.optim.Adam(net.parameters(),3e-3); sc=torch.optim.lr_scheduler.CosineAnnealingLR(o,it)
    for _ in range(it): i=torch.randint(0,N,(bs,)); l=loss(net,i); o.zero_grad(); l.backward(); o.step(); sc.step()
    return net
def save(net,name):
    Ls=[l for l in net if isinstance(l,nn.Linear)]
    with open(pre+name+".net","w") as f:
        f.write(f"{len(Ls)}\n")
        for l in Ls: f.write(f"{l.weight.shape[0]} {l.weight.shape[1]}\n"+" ".join("%.6g"%x for x in l.weight.detach().flatten().tolist())+"\n"+" ".join("%.6g"%x for x in l.bias.tolist())+"\n")
Et=torch.tensor(E); Rw=torch.cat([torch.ones(N,NM,1),torch.tensor(c1[:,:,:3],dtype=torch.float32)],2)   # weight: probability that the attempt happens
bce=nn.BCEWithLogitsLoss(reduction="none"); te=fit(mlp(128,8,4*NM),lambda n,i:(bce(n(X[i]).view(-1,NM,4),Et[i])*Rw[i]).mean(),20000)
TBS=torch.tensor(tbs/100,dtype=torch.float32)
def va(x): q=torch.cumprod(torch.sigmoid(te(x).view(-1,NM,4)),2); return torch.cat([TBS*(1-q[:,:,3]),1+q[:,:,:3].sum(2)],1)
with torch.no_grad(): Y=torch.cat([va(X[k:k+65536]) for k in range(0,N,65536)]); TB,TA=Y[:,:NM],Y[:,NM:].clamp(min=1)
save(te,"teacher")
with torch.no_grad(): TP=torch.cat([torch.sigmoid(te(X[k:k+65536])) for k in range(0,N,65536)]).view(N,NM,4); TR=torch.cat([torch.ones(N,NM,1),torch.cumprod(TP,2)[:,:,:3]],2)
st=fit(mlp(32,8,4*NM),lambda n,i:(bce(n(X[i]).view(-1,NM,4),TP[i])*TR[i]).mean(),40000); save(st,"student")
def tab(n):
    q=torch.cat([torch.cumprod(torch.sigmoid(n(X[k:k+65536]).view(-1,NM,4)),2) for k in range(0,N,65536)]); return TBS*(1-q[:,:,3]),1+q[:,:,:3].sum(2),q[:,:,0]
GR=torch.tensor(GR)
def val(a,g=None):
    a=a[:,None]; k=slice(None) if g is None else GR==g; b,q,e=(z.gather(1,a)[k].mean() for z in (B,A,E1)); return round(float(b/q*100),1),round(float(e),3)
with torch.no_grad():
    one=torch.ones(N,1); TT,SS=tab(te),tab(st)
    for gname,q in (("etoile",0),("UMi NLOS",1),("UMi LOS",2)):
        for nm,(b,c,e) in (("teacher",TT),("student",SS)):
            print(gname,nm,"own",val((b/c).argmax(1),q),"bler",[(tg,)+val(NM-1-(torch.cat([one<2,(e<=tg)[:,1:]],1).flip(1)).float().argmax(1),q) for tg in (.1,.2,.3)],"price",[(p,)+val((b-p*c).argmax(1),q) for p in (1.,1.4,1.8,2.5,4.)])
print("done",round(time.time()-t0))
