"""Overshoot as in the experiment (overshoot_*.csv, overshoot_timing_*.csv): time and depth of the minimum of tau below its
final level, model against T0244, T0245, T0242. Usage: overshoot.py EXTRACT_DIR -> overshoot_model.csv
The model's final level is the mean over 8 to 10 ms after the nucleation. Times in ms after the front reaches the fault end."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from measure import RUN_LIST, lp
HERE = Path(__file__).parent; rows = []
for r in RUN_LIST:
    p = Path(sys.argv[1]) / f"{r['run']}.npz"
    if r["mesh_mm"] != 1 or not p.exists(): continue
    z = np.load(p)
    for n in sorted({int(k[2:k.index("__")]) for k in z.files}):
        g = lambda k: z[f"ev{n}__{k}"]; t = g("t"); tle = float(g("tle")); y, arr = g("y"), g("arr"); f = np.isfinite(arr)
        for i, yg in [(-1, -1.0)] + list(enumerate(g("yg"))):
            x = g("load") if i < 0 else g("tau")[i] * np.sign(g("tau")[i][250]); a = 0.0 if i < 0 else np.interp(yg, y[f], arr[f])
            fin = x[t > 8].mean(); bef = x[(t > -0.29) & (t < a - 0.15 if a > 0 else t < -0.02)].mean(); l2, l5 = lp(x, 2e3), lp(x, 5e3)
            w = (t > tle + 0.3) & (t < 9.7); k = np.flatnonzero(w)[np.argmin(l2[w])]; b = np.flatnonzero((t > a + 0.02) & (l5 < fin))
            rows.append(dict(r, event=n, y=yg, minimum=t[k] - tle, onset=t[b[0]] - tle if len(b) else np.nan, depth=fin - l2[k], ratio=(fin - l2[k]) / (bef - fin), min_level=l2[k], final=fin, before=bef))
d = pd.DataFrame(rows); d.round(4).to_csv(HERE / "overshoot_model.csv", index=False); d["where"] = np.where(d.y < 0, "load", "gauges")
print(d.groupby(["where", "damping", "fault"])[["onset", "minimum", "depth", "ratio", "before", "final"]].quantile([.25, .5, .75]).unstack().round(3).to_string())
q = d[d.damping == "solid + boundary"]; print(q.groupby(["fault", "y"])[["onset", "minimum", "depth", "ratio"]].median().round(3).to_string())
q = d[(d.y < 0)]; print(q.groupby(["damping", "sigma_n", "fault"])[["minimum", "ratio"]].median().unstack().round(3).to_string())
