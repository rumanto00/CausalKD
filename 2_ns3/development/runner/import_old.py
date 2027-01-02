import shutil,glob,os
A={"olla":"olla10","olla05":"olla05","olla2":"olla20","ckd":"ckd-100","ckd14":"ckd-140","bler10":"bler-10","bler20":"bler-20","own":"own-0"}
for d,e in(("em7","munich"),("eu7","umi")):
    for f in glob.glob(f"/path/to/work/ns3/dev/{d}/*"):
        b=os.path.basename(f)
        if "." in b: continue
        _,s,a=b.split("_")
        if a in A:
            t=f"raw/{e}_U32_s{0 if a=='olla' else 50}_seed{s}_{A[a]}"
            if not os.path.exists(t): shutil.copy(f,t)
