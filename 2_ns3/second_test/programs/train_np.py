"""Teacher and students for the ns-3 cell, NumPy only. Same networks, losses, optimizer and step counts as train.py / train8.py (PyTorch).
python3 train_np.py full|live OUTPREFIX SEED DATA...      full: .npz with X, E (failure probability of every MCS and attempt)   live: .smp files of ckd-live
Writes OUTPREFIX_{T128,S32,S16,S8,N32,N16,N8}.net   S: distilled from T128, N: fitted to the labels without a teacher"""
import sys,time,numpy as np
NM=28
def sig(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
class Net:
    def __init__(s,h,rng,d=8,o=4*NM):   # PyTorch's default initialization
        s.p=[]
        for a,b in((d,h),(h,h),(h,o)): k=1/np.sqrt(a); s.p+=[rng.uniform(-k,k,(b,a)).astype(np.float32),rng.uniform(-k,k,b).astype(np.float32)]
    def f(s,x,keep=False):
        W1,b1,W2,b2,W3,b3=s.p; a1=np.maximum(x@W1.T+b1,0); a2=np.maximum(a1@W2.T+b2,0); z=a2@W3.T+b3; return (z,a1,a2) if keep else z
    def g(s,x,a1,a2,dz):
        W1,b1,W2,b2,W3,b3=s.p; d2=(dz@W3)*(a2>0); d1=(d2@W2)*(a1>0); return [d1.T@x,d1.sum(0),d2.T@a1,d2.sum(0),dz.T@a2,dz.sum(0)]
    def save(s,n):
        with open(n,"w") as f:
            f.write("3\n")
            for W,b in zip(s.p[::2],s.p[1::2]): f.write("%d %d\n"%W.shape+" ".join("%.6g"%v for v in W.ravel())+"\n"+" ".join("%.6g"%v for v in b)+"\n")
def fit(net,N,X,grad,steps,rng,bs=2048,lr=3e-3):
    m=[np.zeros_like(p) for p in net.p]; v=[np.zeros_like(p) for p in net.p]
    for t in range(1,steps+1):
        i=rng.integers(0,N,bs); x=X[i]; z,a1,a2=net.f(x,True); G=net.g(x,a1,a2,grad(z.reshape(bs,NM,4),i).reshape(bs,-1)); e=lr*.5*(1+np.cos(np.pi*(t-1)/steps)); c1=1-.9**t; c2=1-.999**t
        for p,g,mm,vv in zip(net.p,G,m,v): mm*=.9; mm+=.1*g; vv*=.999; vv+=.001*g*g; p-=e*(mm/c1)/(np.sqrt(vv/c2)+1e-8)
    return net
def read_live(fs):
    D=np.concatenate([np.loadtxt(f,dtype=np.float32,ndmin=2) for f in fs]); return D[:,:8],D[:,8].astype(int),D[:,9].astype(int),D[:,10].astype(int)
def main():
    kind,out,seed,fs=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:]; rng=np.random.default_rng(seed); t0=time.time()
    if kind=="full":
        Z=[np.load(f) for f in fs]; X=np.concatenate([z["X"] for z in Z]).astype(np.float32); E=np.concatenate([z["E"] for z in Z]).astype(np.float32); N=len(X); W=np.concatenate([np.ones((N,NM,1),np.float32),np.cumprod(E,2)[:,:,:3]],2); n=2048*NM*4
        lab=lambda z,i:(sig(z)-E[i])*W[i]/n
    else:
        X,M,T,K=read_live(fs); N=len(X); J=np.arange(4)[None]; Y=(J<(T-K)[:,None]).astype(np.float32); W=(J<T[:,None]).astype(np.float32); R=np.arange(2048)   # attempts made; all but a final success failed
        def lab(z,i): g=np.zeros_like(z); k=M[i]; g[R,k]=(sig(z[R,k])-Y[i])*W[i]/(2048*4); return g
    if kind=="live":
        D=np.concatenate([np.loadtxt(f,usecols=(8,11,12),dtype=int,ndmin=2) for f in fs]); d=D[:,0]-D[:,2]; p=np.percentile(d,[.5,5,50,95,99.5]); print("MCS minus the corrected report: 0.5, 5, 50, 95, 99.5%",p.tolist(),"random share",round(float(D[:,1].mean()),3)); open(out+".window","w").write("%d %d"%(p[0],p[4]))
    print(kind,"samples",N,flush=True)
    te=fit(Net(128,rng),N,X,lab,20000,rng); te.save(out+"_T128.net"); print("teacher",round(time.time()-t0),flush=True)
    P=np.concatenate([sig(te.f(X[k:k+65536])) for k in range(0,N,65536)]).reshape(N,NM,4); V=np.concatenate([np.ones((N,NM,1),np.float32),np.cumprod(P,2)[:,:,:3]],2); n=2048*NM*4
    kd=lambda z,i:(sig(z)-P[i])*V[i]/n
    for h in(32,16,8):
        fit(Net(h,rng),N,X,kd,40000,rng).save(out+"_S%d.net"%h); fit(Net(h,rng),N,X,lab,40000,rng).save(out+"_N%d.net"%h); print(h,round(time.time()-t0),flush=True)
if __name__=="__main__": main()
