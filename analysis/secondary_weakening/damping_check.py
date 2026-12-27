"""Does damping remove the weakening during slip? Fall of tau / sigma_n between 100 and 300 us after the front at the gauge
(low-pass 20 kHz), and on the fault from 10 um of slip to the minimum before the slip stops. Usage: damping_check.py EXTRACT_DIR"""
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
        g = lambda k: z[f"ev{n}__{k}"]; t = g("t") * 1e3; y, arr = g("y"), g("arr") * 1e3; f = np.isfinite(arr)
        for i, yg in enumerate(g("yg")):
            a = np.interp(yg, y[f], arr[f]); x = g("tau")[i]; x = lp(x * np.sign(x[250]), 20e3)
            m = lambda q: x[np.abs(t - a - q) <= 10].mean()
            rows.append(dict(r, event=n, y=yg, before=x[t < a - 100].mean() if (t < a - 100).any() else np.nan, at100=m(100), at300=m(300)))
d = pd.DataFrame(rows); d["fall_100_300"] = d.at100 - d.at300; d.round(4).to_csv(HERE / "damping_check.csv", index=False)
if __name__ == "__main__":
    print(d.groupby(["fault", "y", "damping"]).fall_100_300.median().unstack().round(3))
    print(d[d.y.isin([230, 250, 270])].groupby(["fault", "damping"]).fall_100_300.agg(["median", "min", "max", "size"]).round(3)); print(d.groupby(["damping", "fault"]).run.nunique())
    N = pd.read_csv(HERE / "fault_nodes.csv.gz"); N = N[(N.mesh_mm == 1) & N.y.between(150, 340)]; N["fall"] = N.tau_10um - N.mu_tau_min
    print(N.groupby(["fault", "damping"]).fall.median().round(4))
    z = np.load(HERE.parent / "damping_comparison/experiment_traces.npz"); t = z["t"] * 1e3
    for e in ("T0244", "T0245", "T0242"):
        v = z[e]; q = v[:, np.abs(t - 100) <= 10].mean(1) - v[:, np.abs(t - 300) <= 10].mean(1); print(e, np.nanpercentile(q, [25, 50, 75]).round(3))
