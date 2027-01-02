import subprocess,itertools,time
J=[(s,[3,10,30,60,100][s%5]) for s in range(1000,1080)]; R=[]
while J or R:
    while J and len(R)<2: s,v=J.pop(0); R.append(subprocess.Popen(["bash","r.sh","--U=8","--radius=250",f"--seed={s}",f"--speed={v}","--mode=label","--ctl=olla","--simT=2.2","--every=8",f"--rtt=5",f"--out=lab/{s}_{v}"]))
    time.sleep(.3); R=[p for p in R if p.poll() is None]
print("done")
