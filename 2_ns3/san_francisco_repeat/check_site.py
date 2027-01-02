"""check_site.py FOLDER: measures the heights of a traced site again, from the node files and the untouched scene"""
import mitsuba as mi; mi.set_variant("llvm_ad_mono_polarized")
import sys,numpy as np,sionna.rt as rt
d=sys.argv[1]; s=rt.load_scene(rt.scene.san_francisco,merge_shapes=False); g=mi.load_dict({"type":"scene","m":s.objects["Terrain"].mi_mesh})
Q=np.array([np.loadtxt(f"{d}/Output/Ns3/NodesPosition/device{i}.csv",delimiter=",") for i in range(33)]); L=open(d+"/ue.txt").read().split("\n"); U=np.array([[float(x) for x in l.split()] for l in L[1:33]]); assert len(U)==32 and abs(Q[1:,:2]-U[:,:2]).max()<1e-3
def ray(S,P,z,u): P=np.atleast_2d(P).astype("f4"); i=S.ray_intersect(mi.Ray3f(mi.Point3f(P[:,0],P[:,1],np.broadcast_to(z,len(P)).astype("f4")),mi.Vector3f(0,0,u))); return np.where(np.array(i.is_valid()),np.array(i.t),np.inf)
h=Q[:,2]-(1500-ray(g,Q[:,:2],1500.,-1)); assert abs(h[0]-25)<.05 and abs(h[1:]-1.5).max()<.05,("heights",h)
assert np.isinf(ray(s.mi_scene,Q[:1,:2],Q[0,2],1)).all(),"something above the gNB"
b=ray(s.mi_scene,Q[1:,:2],Q[1:,2],-1); assert abs(b-1.5).max()<.05,("a user does not stand on the ground",b)
print("OK gNB",round(h[0],2),"users",h[1:].min().round(2),h[1:].max().round(2),"m above ground; ground",(Q[1:,2]-1.5).min().round(1),"to",(Q[1:,2]-1.5).max().round(1),"m; users under a roof",int(np.isfinite(ray(s.mi_scene,Q[1:,:2],Q[1:,2],1)).sum()))
