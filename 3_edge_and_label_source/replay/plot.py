from pathlib import Path
import json,statistics
P=Path(__file__).resolve().parent
m=json.loads((P/'metrics.json').read_text())[:3]
with (P.parent/'trajectory.tex').open('w') as f:
 print(r"""\begin{figure}[!t]
\centering
\begin{tikzpicture}
\begin{axis}[width=.98\columnwidth,height=44mm,ymin=0,ymax=110,
xlabel={Evaluation period (15-day blocks)},ylabel={Mean backlog (slots)},
tick label style={font=\scriptsize},label style={font=\footnotesize},
xtick={1,3,5,7,9,11,13},grid=major,grid style={gray!20},
legend style={font=\scriptsize,at={(0.025,0.965)},anchor=north west,draw=none}]
""",file=f)
 for j,opt in enumerate(['black,thick,mark=o,mark size=2pt','red!75!black,thick,mark=triangle*,mark size=1.5pt','blue!70!black,dashed,thick,mark=+,mark size=1.8pt']):
  print(r'\addplot['+opt+'] coordinates {'+' '.join('(%d,%.4f)'%(i+1,statistics.mean(r['trajectory'][i][j] for r in m)) for i in range(14))+'};',file=f)
 print(r"""\legend{Teacher,Student,Queue trigger}
\end{axis}
\end{tikzpicture}
\caption{Mean backlog across the four rings sharing one traffic series, averaged over sites and three seeds at load 3.5. The teacher and queue-triggered trajectories nearly coincide. Each block spans 2160 slots.}\label{fig:traj}
\end{figure}""",file=f)
