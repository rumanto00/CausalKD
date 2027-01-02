import collections,json,sys
P={};N=collections.defaultdict(list);X=collections.defaultdict(list)
for l in open('chk.dec'):
    w=l.split(); k=(w[1],w[3])
    if w[0]=='D': P[k]=int(w[5]); N[int(w[2])].append((int(w[1]),int(w[5])))
    elif int(w[4])>0 and k in P: X[int(w[2])-5].append((int(w[1]),P[k]))
if __name__=='__main__':
    for a in range(1925,1945): print(a,'new',sum(n for _,n in N[a]),'retx',sum(n for _,n in X[a]),'tot',sum(n for _,n in N[a]+X[a]),N[a],X[a])
    print(collections.Counter(sum(n for _,n in N[a]+X[a]) for a in range(1210,2790)).most_common(6))
