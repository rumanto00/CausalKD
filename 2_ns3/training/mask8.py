"""Two extra comparators for the LENA study, on exactly the states that trained n7_student.net (train.py lab n7_ 0).
  log   conventional KD: the same teacher and student networks and losses, but labels come from the OLLA 10% log: one MCS per state, sampled ACK/NACK
  logx  same, but the log explores: the MCS is OLLA-like with a random shift of -2.5..3 dB per pass (stronger than an operating log)
  nd    no teacher: the 32x32 student is fitted directly to the intervention labels
Usage: train8.py LAB OUTPREFIX SEED"""
import re
src=open("train.py").read(); head=src[:src.index("bce=nn.BCEWithLogitsLoss")]
head=head.replace("co=0.; sh=g.uniform(-3,2.5)","co=0.; sh=g.uniform(-3,2.5); of=0.; lg={}")
o="e=Eu[lt[k]]; a=np.where(thr<=r1+co-sh)[0]; a=a[-1] if len(a) else 0\n"; assert head.count(o)==1
head=head.replace(o,o+'''                mo=np.where(thr<=r1-of)[0]; mo=mo[-1] if len(mo) else 0
                draw=lambda m: next((q for q in range(4) if g2.random()>=e[4*m+q]),4)      # failed attempts, 4: lost
                lg[lt[k]]=(mo,draw(mo),a,draw(a))
                for _ in range(max(1,int(8/P+g2.random()))): of=min(max(of+(.9 if g2.random()<e[4*mo] else -.1),-10),10)   # OLLA at 10%, as in the cell
''')
head=head.replace("    return out\n","    LOG.append(lg); return out\n").replace("X,E,GR=[],[],[]","X,E,GR=[],[],[]; LOG=[]; LL=[]; g2=np.random.default_rng(777)").replace("E.append(L[u][t]);","E.append(L[u][t]); LL.append(LOG[-1][t]);")
exec(head)
LL=np.array(LL); bce=nn.BCEWithLogitsLoss(reduction="none"); print("OLLA log: first-attempt error %.3f, distinct MCS %d; exploring log error %.3f"%((LL[:,1]>0).mean(),len(set(LL[:,0])),(LL[:,3]>0).mean()),flush=True)
TBS=torch.tensor(tbs/100,dtype=torch.float32); GR=torch.tensor(GR)
def distil(te):
    with torch.no_grad(): TP=torch.cat([torch.sigmoid(te(X[k:k+65536])) for k in range(0,N,65536)]).view(N,NM,4); TR=torch.cat([torch.ones(N,NM,1),torch.cumprod(TP,2)[:,:,:3]],2)
    return fit(mlp(32,8,4*NM),lambda n,i:(bce(n(X[i]).view(-1,NM,4),TP[i])*TR[i]).mean(),40000)
def logteacher(m,f):
    m=torch.tensor(m); y=torch.tensor((np.arange(4)[None]<f[:,None]).astype(np.float32)); w=torch.tensor((np.arange(4)[None]<=f[:,None]).astype(np.float32))
    return fit(mlp(128,8,4*NM),lambda n,i:(bce(n(X[i]).view(-1,NM,4)[torch.arange(len(i)),m[i]],y[i])*w[i]).mean(),20000)
def load(name):
    f=open(name).read().split("\n"); L=[]; j=1
    for _ in range(int(f[0])):
        r,c=map(int,f[j].split()); l=nn.Linear(c,r); l.weight.data=torch.tensor(np.array(f[j+1].split(),np.float32).reshape(r,c)); l.bias.data=torch.tensor(np.array(f[j+2].split(),np.float32)); L+=[l,nn.ReLU()]; j+=3
    return nn.Sequential(*L[:-1])
def tab(n):
    q=torch.cat([torch.cumprod(torch.sigmoid(n(X[k:k+65536]).view(-1,NM,4)),2) for k in range(0,N,65536)]); return TBS*(1-q[:,:,3]),1+q[:,:,:3].sum(2)
def val(a,g):
    a=a[:,None]; k=GR==g; b,q,e=(z.gather(1,a)[k].mean() for z in (B,A,E1)); return round(float(b/q*100),1),round(float(e),3)
def show(nm,n):
    with torch.no_grad(): b,c=tab(n)
    for gname,q in (("etoile",0),("UMi NLOS",1),("UMi LOS",2)): print(nm,gname,"price",[(p,)+val((b-p*c).argmax(1),q) for p in (1.,1.4,1.8,2.5,4.)],flush=True)
mc=np.array([ (np.searchsorted(1,1)) for _ in ()]) if False else None
r1=(X[:,0]*10+12+X[:,7]*5).numpy(); ref=np.array([(lambda a:a[-1] if len(a) else 0)(np.where(thr<=v)[0]) for v in np.unique(r1)]); ref=ref[np.searchsorted(np.unique(r1),r1)]
rf=torch.tensor(ref)[:,None]; ms=torch.arange(NM)[None]
for nm,c in (("log",0),("logx",2)):
    d=LL[:,c]-ref; lo,hi=np.quantile(d,[.05,.95]).astype(int); n=load("n8_"+nm+".net"); print(nm,"logged MCS minus corrected-report MCS: 5-95%",lo,hi)
    with torch.no_grad(): b,cc=tab(n)
    ok=(ms>=(rf+int(lo)).clamp(0,NM-1))&(ms<=(rf+int(hi)).clamp(0,NM-1))
    for gname,q in (("etoile",0),("UMi NLOS",1),("UMi LOS",2)): print("  masked",nm,gname,[(p,)+val(torch.where(ok,b-p*cc,torch.tensor(-1e9)).argmax(1),q) for p in (1.,1.4,1.8,2.5,4.)],flush=True)
