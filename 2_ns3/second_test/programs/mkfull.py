"""Label files (.lab) of the 8-user label cells -> one .npz with X, E; the state construction is that of train.py, unchanged.  python3 mkfull.py LABDIR OUT.npz SEED"""
import sys,os
here=os.path.dirname(os.path.abspath(__file__)); src=open(os.path.join(here,"train.py")).read(); out=sys.argv[2]
src=src[:src.index("X=np.array(X,np.float32)")].replace("import sys,glob,numpy as np,torch,torch.nn as nn,time","import sys,glob,numpy as np,time").replace("torch.set_num_threads(2); torch.manual_seed(seed); ","")
exec(src); X=np.array(X,np.float32); E=np.array(E,np.float32).reshape(-1,NM,4); np.savez(out,X=X,E=E,GR=np.array(GR),tbs=tbs,thr=thr); print(X.shape)
