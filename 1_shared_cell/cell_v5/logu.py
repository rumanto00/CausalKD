import sys; src=open("test5.py").read(); src=src[:src.index("TG = {")]
exec(src)
D={}
for c,kw in {"U8":COND["U8"],"U32":COND["U32"]}.items():
    U=kw["U"]; cen=np.random.default_rng(seed+7).uniform(LO,HI,(100,U)); D[c+"_cen"]=cen
    for k,p in {"olla":None,"bler15":P["bler15"],"own":P["own"],"ckd":P["ckd"],"ckd12":P["ckd12"]}.items():
        r=cell(p,**kw)
        for n_,v in zip(("thr","stu","f1","new","rx"),r): D[f"{c}_{k}_{n_}"]=v
np.savez_compressed(out,**D); print("done")
