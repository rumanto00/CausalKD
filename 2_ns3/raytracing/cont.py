import sys,numpy as np
d=sys.argv[1]; L=open(d+"/ue.txt").read().split("\n"); st=float(L[0]); fc=3.5e9; R=[];R0=[]
for i in range(12):
    v=np.array(L[i+1].split()[2:],float); f=open(f"{d}/Output/Ns3/Channel/Tx0Rx{i+1}.txt").read().split("\n"); S=[]
    for k in range(20):
        b=[np.array(x.split(","),float) for x in f[k*8+1:k*8+8]] if False else None
    j=0
    for k in range(20):
        n=int(f[j]); S.append([np.array(x.split(","),float) for x in f[j+1:j+8]]); j+=8
    def H(s,t):
        tau,a,ph,_,_,th,az=s; th,az=np.radians(th),np.radians(az); dop=2*np.pi*t*fc/3e8*(np.sin(th)*np.cos(az)*v[0]+np.sin(th)*np.sin(az)*v[1])
        return np.sum(a*np.exp(1j*(ph-4*np.pi*fc*tau+dop)))
    for k in range(19):
        x=H(S[k+1],0); R.append(abs(H(S[k],st)-x)/abs(x)); R0.append(abs(H(S[k],0)-x)/abs(x))
print("median mismatch at step edges: with Doppler %.3f, frozen %.3f"%(np.median(R),np.median(R0)))
