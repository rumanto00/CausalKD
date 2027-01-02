import numpy as np
# expected SINR from the Sionna trace files against the SINR that LENA's receiver measured
d="rt/m1"; fc=3.5e9; N=10**((-174+22-30)/10); L=open(d+"/ue.txt").read().split("\n"); D=np.loadtxt("evm/t.dbg"); R=[]
psd=1/20e6; f0=fc+np.linspace(-9.18e6,9.18e6,52)
for i in range(32):
    f=open(f"{d}/Output/Ns3/Channel/Tx0Rx{i+1}.txt").read().split("\n"); j=0; S=[]
    for k in range(20): S.append([np.array(x.split(","),float) for x in f[j+1:j+8]]); j+=8
    v=np.array(L[i+1].split()[2:],float)
    for t,_,q in D[D[:,1]==i][::7]:
        s=t*5e-4+2e-4; k=int(s/.05); tau,a,ph,_,_,th,az=S[k]; th,az=np.radians(th),np.radians(az)
        x=ph-4*np.pi*fc*tau+2*np.pi*(s-k*.05)*fc/3e8*np.sin(th)*(np.cos(az)*v[0]+np.sin(az)*v[1]); H=(a*np.exp(1j*(x-2*np.pi*(f0[:,None]-fc)*tau))).sum(1)
        R.append(10*np.log10((abs(H)**2).mean()*psd/N)-q)
R=np.array(R); print("expected minus simulated SINR dB: median %.2f, 5-95%% %.2f..%.2f, n %d"%(np.median(R),*np.percentile(R,[5,95]),len(R)))
