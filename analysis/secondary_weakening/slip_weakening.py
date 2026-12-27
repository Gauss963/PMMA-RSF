"""Slip-weakening curves on the fault plane: where the first dip after D_c is, full against short fault.

Usage: slip_weakening.py EXTRACT_DIR     writes first_dip.csv
In the model tau on the sliding fault is mu_k times the local normal stress once the slip is past D_c, so the dip is a dip of the
local normal stress. first_dip.csv: every third fault node of every event; dip = first minimum of the normal stress (15 us mean,
prominence 0.006 sigma_n) after 10 um of slip and within 300 us of the front. distance = position minus the start of the contact.
lag_us = dip minus front; slip_rate = mean from the front (D_c) to the dip, m/s; local_sn: local / mean normal stress just after D_c.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.signal import find_peaks
from measure import RUN_LIST
HERE = Path(__file__).resolve().parent; SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None
DC = 9.3   # um, all runs of RUN_LIST
mean15 = lambda x: np.convolve(x, np.ones(15) / 15, "same")


def dip(t, sn, slip, arrival, prominence):
    k0 = np.searchsorted(t, arrival - 30); s = slip - slip[k0]; k1 = np.searchsorted(s, 10.0) + 15; k2 = np.searchsorted(t, min(arrival + 300, 600)); x = mean15(sn)
    p = find_peaks(-x[k1:k2], prominence=prominence)[0]
    return (t[k1 + p[0]], s[k1 + p[0]], x[k1] - x[k1 + p[0]], x[k1]) if len(p) else None


def dips(r):
    z = np.load(SRC / f"{r['run']}.npz"); A = []
    for n in sorted({int(k[2:k.index("__")]) for k in z.files}):
        g = lambda k: z[f"ev{n}__{k}"]; t, y, arr, sl, sn = g("t") * 1e3, g("y"), g("arr") * 1e3, g("slip"), g("sn_local"); fin = np.isfinite(arr); meta = dict(r, event=n)
        for j in np.flatnonzero(fin)[::3]:
            if (d := dip(t, sn[:, j], sl[:, j], arr[j], .006)): A.append(dict(meta, y=y[j], distance=y[j] - (0 if r["fault"] == "long" else 100), front_us=arr[j], rupture_us=1e3 * float(g("tle")), dip_us=d[0], slip_um=d[1], depth=d[2], lag_us=d[0] - arr[j], slip_rate=(d[1] - DC) / (d[0] - arr[j]), local_sn=d[3]))
    return A


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: D = pd.DataFrame([a for A in ex.map(dips, RUN_LIST) for a in A])
    D.round(4).to_csv(HERE / "first_dip.csv", index=False); D = D[D.sigma_n >= 6].assign(slip_n=lambda d: d.slip_um / d.sigma_n, rate_n=lambda d: d.slip_rate / d.sigma_n)
    for name, k, lo, hi in (("same position, 200-290 mm", "y", 200, 290), ("same distance from the loading end, 125-200 mm", "distance", 125, 200)):
        q = D[D[k].between(lo, hi)]; b = q.groupby(["fault", q[k] // 12.5])[["front_us", "dip_us", "lag_us", "slip_n", "rate_n", "local_sn"]].median(); print(name); print(b.groupby("fault").mean().round(3).to_string())
        print("short / full:", (b.xs("short", level="fault") / b.xs("long", level="fault")).median().round(2).to_dict())
