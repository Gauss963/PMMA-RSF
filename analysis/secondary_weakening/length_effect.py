"""Load minimum against rupture duration T (both from the nucleation, us), h = 1 mm, events 3 to 8: line fitted to the long fault,
and what is left of the short-fault times after that line (an extrapolation: T 296-337 us long, 181-266 us short)."""
from pathlib import Path
import pandas as pd, numpy as np
g=pd.read_csv(Path(__file__).parent / 'gauges.csv'); g=g[(g.mesh_mm==1.0)&(g.event>=3)]
for d in g.damping.unique():
  e=g[g.damping==d].groupby(['fault','run','event'],as_index=False).agg(T=('front_at_end_us','first'),lm=('load_min','first'))
  L,S=e[e.fault=='long'],e[e.fault=='short']; p=np.polyfit(L['T'],L.lm,1); r=S.lm-np.polyval(p,S['T'])
  print(d,'n',len(L),len(S),'T',L['T'].median().round(),S['T'].median().round(),'min',L.lm.median().round(),S.lm.median().round(),'slope',p[0].round(2),'range long T',L['T'].min().round(),L['T'].max().round(),'short',S['T'].min().round(),S['T'].max().round(),'residual short',r.median().round(1),r.quantile([.1,.9]).round(0).tolist())
