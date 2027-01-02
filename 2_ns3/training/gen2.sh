sp=(3 10 30 60 100)
( for k in $(seq 1100 1127); do v=${sp[$((k%5))]}; bash r.sh --U=8 --radius=400 --cond=LOS --nf=22 --seed=$k --speed=$v --mode=label --ctl=olla --simT=2.2 --every=8 --rtt=5 --out=lab/${k}_$v; done; echo LOSdone ) &
for k in $(seq 200 215); do v=${sp[$((k%5))]}; python3 rt.py $k rt/e$k 8 $v 45 etoile > rt/e$k.log 2>&1 && bash r.sh --U=8 --traces=rt/e$k/ --nf=22 --seed=$k --speed=$v --mode=label --ctl=olla --simT=2.2 --every=8 --rtt=5 --out=lab/${k}_$v; done
wait; echo ALLDONE
