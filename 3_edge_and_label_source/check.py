import subprocess,sys,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def run(folder,cmd,ref=None):
 d=p/folder
 out=subprocess.check_output([sys.executable,*cmd.split()],cwd=d,text=True)
 if ref and out.strip()!=(d/ref).read_text().strip():raise ValueError(cmd+' differs from '+ref)
 print(cmd,out,sep='\n')
run('.','score.py','result.txt')
run('.','check_identity.py')
run('table_S1_cell','ci_c2.py test_c2')
run('table_S1_cell','ci_cell2.py '+' '.join(f'test_safe/n{s}.json' for s in [11,12,13]))
for prog in ['ci_mec_fix.py','table_mec_fix.py']:run('milan',prog)
run('cesnet','ci.py eval.json')
for prog in ['teacher_gaps.py','cesnet_rings.py']:run('.',prog+' cesnet/eval.json')
for prog,ref in [('summarize','metrics'),('costs','costs')]:
 got=json.loads(subprocess.check_output([sys.executable,p/'replay'/(prog+'.py')],cwd=p/'slim'))
 old=json.loads((p/'replay'/(ref+'.json')).read_text())
 for a,b in zip(got,old,strict=True):
  for k in b:
   if k in ('load','group'):
    if k=='group':assert a[k]==b[k]
    else:
     for x,y in zip(a[k],b[k],strict=True):
      for j in y:np.testing.assert_allclose(x[j],y[j],atol=1e-6)
   else:np.testing.assert_allclose(a[k],b[k],atol=1e-6)
 print(ref,'verified',np.mean([a['utility'] for a in got[:3]],axis=0))
