"""Control: students without a teacher, four times as many steps (160,000).  train_long.py OUTPREFIX SEED files.smp"""
import sys,numpy as np,train_np as t
out,seed,fs=sys.argv[1],int(sys.argv[2]),sys.argv[3:]; rng=np.random.default_rng(seed+100); X,M,T,K=t.read_live(fs); N=len(X); J=np.arange(4)[None]; Y=(J<(T-K)[:,None]).astype(np.float32); W=(J<T[:,None]).astype(np.float32); R=np.arange(2048)
def lab(z,i): g=np.zeros_like(z); k=M[i]; g[R,k]=(t.sig(z[R,k])-Y[i])*W[i]/(2048*4); return g
for h in(16,8): t.fit(t.Net(h,rng),N,X,lab,160000,rng).save(out+"_N%dL.net"%h)
