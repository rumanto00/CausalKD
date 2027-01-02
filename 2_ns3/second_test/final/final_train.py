"""Networks of the final test.  final_train.py PART(0-2)   Trainings 100-116; every network has its own random stream."""
import sys,os,glob,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/.."); import train_np as t
NM=28; part=int(sys.argv[1]); SEEDS=[100+i for i in range(17) if i%3==part]; NETS={"log":["T128","S16","S8","N8","N16L","N8L"],"rnd":["T128","S8","N8L"],"full":["T128","S8"]}
for ki,(k,names) in enumerate(NETS.items()):
    if all(os.path.exists(f"{H}/nets/{k}{s}_{n}.net") for s in SEEDS for n in names): continue
    if k=="full":
        Z=np.load(H+"/../full.npz"); X=Z["X"].astype(np.float32); E=Z["E"].astype(np.float32); N=len(X); W=np.concatenate([np.ones((N,NM,1),np.float32),np.cumprod(E,2)[:,:,:3]],2); lab=lambda z,i:(t.sig(z)-E[i])*W[i]/(2048*NM*4)
    else:
        fs=sorted(glob.glob(f"{H}/../{k}/*.smp")); X,M,T,K=t.read_live(fs); N=len(X); J=np.arange(4)[None]; Y=(J<(T-K)[:,None]).astype(np.float32); W=(J<T[:,None]).astype(np.float32); R=np.arange(2048)
        def lab(z,i): g=np.zeros_like(z); m=M[i]; g[R,m]=(t.sig(z[R,m])-Y[i])*W[i]/(2048*4); return g
    for s in SEEDS:
        P=None
        for n in names:
            f=f"{H}/nets/{k}{s}_{n}.net"; h=int(n.strip("TSNL")); rng=np.random.default_rng([s,ki,h,"TSN".index(n[0]),n.endswith("L")])
            if n!="T128" and os.path.exists(f): continue
            if n=="T128": te=t.fit(t.Net(128,rng),N,X,lab,20000,rng); te.save(f); continue
            if n[0]=="S" and P is None: P=np.concatenate([t.sig(te.f(X[a:a+65536])) for a in range(0,N,65536)]).reshape(N,NM,4); V=np.concatenate([np.ones((N,NM,1),np.float32),np.cumprod(P,2)[:,:,:3]],2)
            t.fit(t.Net(h,rng),N,X,(lambda z,i:(t.sig(z)-P[i])*V[i]/(2048*NM*4)) if n[0]=="S" else lab,160000 if n.endswith("L") else 40000,rng).save(f)
        P=V=None; print(k,s,"done",flush=True)
