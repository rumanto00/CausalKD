"""Finite sanity check, not a formal proof. Two controllers, two times, hidden state."""
from itertools import product
from fractions import Fraction as F
def step(h,u):
    a,b=u
    return (h+a+2*b)%3, 3*a+2*b-7*a*b-h*a+2*h*b
def value(h,policy):
    for_sum=0
    for u in policy:
        h,r=step(h,u)
        for_sum+=r
    return for_sum
policies=list(product(list(product(range(2),repeat=2)),repeat=2))
count=0
for s,b,order in product(policies,policies,[(0,1),(1,0)]):
    states=list(range(3))
    diff=F(sum(value(h,s)-value(h,b) for h in states),3)
    total=0
    for t in range(2):
        u=list(b[t])
        for i in order:
            scores=[]
            for a in (0,1):
                u[i]=a
                scores.append([value(h,[tuple(u),*b[t+1:]]) for h in states])
            q=[F(sum(v),3) for v in scores]
            full=F(sum(map(max,zip(*scores))),3)
            G=full-q[b[t][i]]
            I=full-max(q)
            D=max(q)-q[s[t][i]]
            S=[int(a==s[t][i]) for a in (0,1)]
            residual=[x-y for x,y in zip(q,S)]
            assert min(G,I,D)>=0 and D<=max(residual)-min(residual)
            total+=G-I-D
            u[i]=s[t][i]
        states=[step(h,s[t])[0] for h in states]
    assert total==diff
    count+=1
print(count,"policy-pair/order checks passed")
