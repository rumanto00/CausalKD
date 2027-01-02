# Added after seeing the C result: checks that untuned C does not unfairly slow the teacher. Same weights/inputs, PyTorch (MKL/oneDNN), one thread.
import torch,numpy as np,time,statistics as s
torch.set_num_threads(1); F=torch.nn.functional
def load(nm):
    b=open(nm+".bin","rb").read(); n=np.frombuffer(b,"i4",4); o=16; L=[]
    for k in range(3):
        d,h=int(n[k]),int(n[k+1]); W=np.frombuffer(b,"f4",d*h,o).reshape(d,h).T.copy(); o+=4*d*h; B=np.frombuffer(b,"f4",h,o).copy(); o+=4*h; L+=[(torch.tensor(W),torch.tensor(B))]
    x=torch.tensor(np.frombuffer(b,"f4",512*int(n[0]),o).reshape(512,-1).copy()); o+=2048*int(n[0]); return L,x,torch.tensor(np.frombuffer(b,"f4",512*int(n[3]),o).reshape(512,-1).copy())
def f(L,x): return F.linear(F.relu(F.linear(F.relu(F.linear(x,*L[0])),*L[1])),*L[2])
R={}
with torch.inference_mode():
  for nm in("cell_teacher","cell_student","edge_teacher","edge_student"):
    L,x,y=load(nm); assert (f(L,x)-y).abs().max()<=1e-4*y.abs().max()
    for b in(1,8,64,512):
        xx=x[:b]; reps=[]
        for r in range(3):
            for _ in range(200): f(L,xx)
            T=[]
            for _ in range(2000):
                a=time.perf_counter_ns(); f(L,xx); T.append(time.perf_counter_ns()-a)
            reps.append(s.median(T))
        R[nm,b]=s.median(reps); print("TORCH",nm,b,"median_ns",R[nm,b],reps,flush=True)
for t in("cell","edge"):
    for b in(1,8,64,512): print(t,b,"ratio %.1f"%(R[t+"_teacher",b]/R[t+"_student",b]))
