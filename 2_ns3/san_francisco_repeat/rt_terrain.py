import mitsuba as _m; _m.set_variant("llvm_ad_mono_polarized")
"""Ray-traced channel of one cell in Sionna's Munich scene for SioLENA. rt.py SEED OUTDIR NUE SPEED_KMH"""
import sys,os,time,numpy as np, sionna.rt as rt, mitsuba as mi
seed,out,NU,v=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),float(sys.argv[4])/3.6; g=np.random.default_rng(seed); t0=time.time()
FC=3.5e9; STEP=.05; NT=int(sys.argv[5]) if len(sys.argv)>5 else 52; TX=np.array([8.5,21,27.]); KEEP=40; SC=sys.argv[6] if len(sys.argv)>6 else 'munich'; HB=float(sys.argv[7]) if len(sys.argv)>7 else 25.
s=rt.load_scene(getattr(rt.scene,SC),merge_shapes=True); s.frequency=FC
A=lambda:rt.PlanarArray(num_rows=1,num_cols=1,vertical_spacing=.5,horizontal_spacing=.5,pattern="iso",polarization="V")
s.tx_array=A(); s.rx_array=A(); s.add(rt.Transmitter("tx",TX.tolist())); PS=rt.PathSolver()
_full=rt.load_scene(getattr(rt.scene,SC),merge_shapes=False); _g=[n for n in _full.objects if n.lower() in("terrain","ground","plane")]; assert len(_g)==1,_g
_gs=mi.load_dict({"type":"scene","m":_full.objects[_g[0]].mi_mesh})
def ground(P):
    P=np.atleast_2d(P).astype("f4"); si=_gs.ray_intersect(mi.Ray3f(mi.Point3f(P[:,0],P[:,1],np.full(len(P),2000,"f4")),mi.Vector3f(0,0,-1))); return np.where(np.array(si.is_valid()),2000-np.array(si.t),np.nan)
def snap(P):
    Z=np.nan_to_num(ground(P),nan=-900.)+1.5
    for n in list(s.receivers): s.remove(n)
    for i,p in enumerate(P): s.add(rt.Receiver(f"r{i}",[float(p[0]),float(p[1]),float(Z[i])]))
    q=PS(s,max_depth=5,samples_per_src=300000,diffuse_reflection=False,refraction=False,diffraction=True,seed=1) if DIF else PS(s,max_depth=5,samples_per_src=300000,diffuse_reflection=True,refraction=False,seed=1)
    a,tau=q.cir(normalize_delays=False,out_type="numpy"); a=a[:,0,0,0,:,0]; n=len(P); sh=lambda x:np.array(x).reshape(n,-1)
    return a,sh(tau),*(np.degrees(sh(x)) for x in (q.theta_t,q.phi_t,q.theta_r,q.phi_r))
DIF=True
if SC!="munich":      # site: first random roof-height point from which enough street points are reached
    bb=s.mi_scene.bbox(); lo,hi=np.array(bb.min).ravel(),np.array(bb.max).ravel(); c=(lo+hi)/2; w=(hi-lo)/2
    for q in range(60):
        TX=np.array([c[0]+g.uniform(-.4,.4)*w[0],c[1]+g.uniform(-.4,.4)*w[1],0]); TX[2]=ground(TX[:2])[0]+HB; s.transmitters["tx"].position=mi.Point3f(*[float(x) for x in TX])
        r=np.sqrt(g.uniform(30**2,300**2,150)); th=g.uniform(0,2*np.pi,150); a=snap(np.c_[TX[0]+r*np.cos(th),TX[1]+r*np.sin(th)])[0]
        z=30+10*np.log10((abs(a)**2).sum(1)+1e-30)+79; f=np.mean(z>-3)
        if f>.12 and np.mean(z>0)<.9: break
    else: sys.exit("no site")
    print("site",np.round(TX,1),"reached",round(f,2),"try",q,flush=True)
N0=-174+10*np.log10(20e6)+7+15; GP=[];GV=[];GS=[];tried=0
def gain(P): return 30+10*np.log10((abs(snap(P)[0])**2).sum(1)+1e-30)-N0
while len(GP)<NU+12 and tried<4000:
    n=200; r=np.sqrt(g.uniform(30**2,400**2,n)); th=g.uniform(0,2*np.pi,n); d=g.uniform(0,2*np.pi,n); P=np.c_[TX[0]+r*np.cos(th),TX[1]+r*np.sin(th)]; V=v*np.c_[np.cos(d),np.sin(d)]; tried+=n
    q=gain(P); k=(q>-3)&(q<45); P,V=P[k],V[k]
    if not len(P): continue
    Q=np.array([gain(P+V*t) for t in np.linspace(0,NT*STEP,7)]); k=(Q.min(0)>-8)&(Q.mean(0)>-3)&(Q.mean(0)<45)&(abs(np.diff(Q,axis=0)).max(0)<25)
    GP+=list(P[k]); GV+=list(V[k]); GS+=list(Q.mean(0)[k])
P,V=np.array(GP),np.array(GV); print("tried",tried,"usable",len(P),"mean SNR",np.round(np.sort(GS[:NU])).tolist(),round(time.time()-t0),flush=True); ok=np.arange(len(P))
ok=ok[:NU+12]; assert len(ok)>=NU,"too few users"; P,V=P[ok],V[ok]; SN=[snap(P+V*k*STEP) for k in range(NT)]
alive=np.array([[(abs(S[0][i])>0).any() for i in range(len(P))] for S in SN]).all(0); ok=np.where(alive)[0][:NU]; print("traced",len(P),"with a path at every step",int(alive.sum()),flush=True); assert len(ok)==NU,"too few users"; P,V=P[ok],V[ok]; SN=[tuple(x[ok] for x in S) for S in SN]
for _k in np.linspace(0,NT*STEP,7):
    _q=P+V*_k; _z=ground(_q); assert np.isfinite(_z).all(),"user leaves the terrain"
    _o=np.c_[_q,_z+1.5].astype("f4"); _u=s.mi_scene.ray_intersect(mi.Ray3f(mi.Point3f(*_o.T),mi.Vector3f(0,0,1))); print("t %.2f ground %.1f..%.1f covered users %d"%(_k,_z.min(),_z.max(),int(np.array(_u.is_valid()).sum())),flush=True)
assert abs(TX[2]-ground(TX[:2])[0]-HB)<.01
os.makedirs(out+"/Input",exist_ok=True); [os.makedirs(out+"/Output/Ns3/"+x,exist_ok=True) for x in("NodesPosition","Channel")]
open(out+"/Input/paraCfgCurrent.txt","w").write(f"ParameterName\tmunich\nnumberOfTimeDivisions\t{NT}\ntotalTimeDuration\t{NT*STEP}\ncarrierFrequency\t{FC}\n")
open(out+"/ue.txt","w").write(f"{STEP}\n"+"\n".join("%.4f %.4f %.5f %.5f"%(*p,*w) for p,w in zip(P,V))+"\n")
for i,p in enumerate([TX]+[np.r_[p,z+1.5] for p,z in zip(P,ground(P))]): open(out+f"/Output/Ns3/NodesPosition/device{i}.csv","w").write(",".join("%.4f"%x for x in p)+"\n")
F=[open(out+f"/Output/Ns3/Channel/Tx0Rx{i+1}.txt","w") for i in range(NU)]; H=[open(out+f"/Output/Ns3/Channel/Tx{i+1}Rx0.txt","w") for i in range(NU)]
w=lambda x:",".join("%.17g"%y for y in x)+"\n"
for k in range(NT):
    a,tau,tt,pt,tr,pr=SN[k]
    for i in range(NU):
        j=np.argsort(-abs(a[i]))[:KEEP]; j=j[abs(a[i,j])>0]; assert len(j),(k,i)
        ph=np.mod(np.angle(a[i,j])+4*np.pi*FC*tau[i,j],2*np.pi)   # SioLENA adds -2 pi fc tau twice; undone here
        F[i].write(f"{len(j)}\n"+w(tau[i,j])+w(abs(a[i,j]))+w(ph)+w(tt[i,j])+w(pt[i,j])+w(tr[i,j])+w(pr[i,j])); H[i].write(f"{len(j)}\n"+w(tau[i,j])+w(abs(a[i,j]))+w(ph)+w(tr[i,j])+w(pr[i,j])+w(tt[i,j])+w(pt[i,j]))
print("done",round(time.time()-t0))

for h in F+H: h.close()
