"""Re-run locked code using a portable copy of only the required input window."""
import tempfile, shutil, subprocess,sys
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
 d=Path(td)
 for f in ('validate.py','score.py','s14.pt','s15.pt','s16.pt','week.npz'):shutil.copy(p/f,d)
 src=(p/'runtime.py').read_text().replace('S,G=sites()',"""data=np.load(P/'week.npz')
G={'test':data['ids']}
S={int(i):np.pad(x,(266*144,0)) for i,x in zip(data['ids'],data['x'])}""")
 (d/'runtime.py').write_text(src)
 for script in ('validate.py','score.py'):subprocess.run([sys.executable,script],cwd=d,check=True)
 for s in (14,15,16):
  name=f'out{s}.npz'
  a,b=np.load(p/name),np.load(d/name)
  for k in ('ids','u','calls'):np.testing.assert_array_equal(a[k],b[k])
 print('Exact layout, utility and teacher-count match. Timing excluded.')
