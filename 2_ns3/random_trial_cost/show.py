import json,glob,collections,numpy as np
D=[json.load(open(f)) for f in glob.glob(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/runs/*.json') if '/o_' not in f]
b={(d['nf'],d['seed']):d for d in D if d['eps']==0}; G=collections.defaultdict(list)
for d in D:
    k=(d['nf'],d['seed'])
    if d['eps'] and k in b: B=b[k]; G[d['nf'],d['name'],d['eps']].append((100*(1-d['mac']/B['mac']),100*(1-d['udp']/B['udp']),100*d['random']/d['blocks'],100*d['lostR']/max(d['random'],1)))
for k,b0 in sorted(b.items()): print(k,'OLLA mac %.2f udp %.2f Mbps, bytes per symbol %.0f'%(b0['mac'],b0['udp'],b0['mac']*1e6/8/b0['sym']*1.0))
for k,v in sorted(G.items()): print(k,'n',len(v),'loss MAC %.1f (%.1f..%.1f) UDP %.1f (%.1f..%.1f) random share %.1f lost for good %.0f%%'%(np.mean([x[0] for x in v]),min(x[0] for x in v),max(x[0] for x in v),np.mean([x[1] for x in v]),min(x[1] for x in v),max(x[1] for x in v),np.mean([x[2] for x in v]),np.mean([x[3] for x in v])))
