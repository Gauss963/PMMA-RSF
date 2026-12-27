"""Times of the stress minimum on the long and the short fault, from the files of extract.py, as in the experiment notebooks.

Usage: measure.py EXTRACT_DIR      writes gauges.csv (events x gauges) and fault_nodes.csv.gz (events x fault nodes)
gauges:  arrival      front (D_c) at the gauge
         pulse_end    maximum of the slip from the strain, 2 Cf int d(eps_yy) dt, looked for up to 0.5 ms after the front
                      is at the far end of the fault (local_slip_*.csv of the experiment)
         tau_min      minimum of tau between the arrival - 20 us and pulse_end, low-pass 100 kHz (same table)
         plateau      median tau from 60 us after the arrival to 100 us after the front is at the far end; reached: first time
                      tau (100 kHz) is within 0.01 sigma_n of it
         second_drop  after that, tau (20 kHz) stays 0.02 sigma_n below the plateau for 40 us: the second fall begins
         dip          minimum of tau (low-pass 20 kHz) 0.4 to 1.0 ms after the nucleation, the first one after the slip
         load_knee    load record (20 kHz): fastest fall; load_min its first minimum (before 1.1 ms)
         overshoot    minimum of tau (low-pass 2 kHz) from 0.5 ms after the front is at the far end (overshoot_*.csv)
nodes:   arrest       95 % of the slip reached at 1.5 ms after the nucleation
         tau_min      minimum of the sliding shear traction between D_c and arrest; sn_min the same of the local normal stress
All times in us after the nucleation unless named after_front.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent / "damping_comparison"))
import runs  # noqa: E402

DAMPING = "solid + boundary"   # the one condition of this folder (damping is compared in ../damping_comparison)
RUN_LIST = [r for r in runs.RUN_LIST if r["damping"] == DAMPING and r["mesh_mm"] == 1]

FS = 1e6
lp = lambda x, f: sosfiltfilt(butter(4, f, fs=FS, output="sos"), x)
smooth = lambda a, n: np.apply_along_axis(lambda c: np.convolve(c, np.ones(n) / n, "same"), 0, a)


def measure(z, n, meta):
    g = lambda k: z[f"ev{n}__{k}"]
    t, y, arr, tle = g("t") * 1e3, g("y"), g("arr") * 1e3, float(g("tle")) * 1e3   # us
    fin = np.isfinite(arr); rows, nodes = [], []; meta = dict(meta, event=n, front_at_end_us=tle, y_end=y.max())
    tau, eyy = g("tau"), g("eyy"); st, sl, sn = g("strength"), g("slip"), g("sn_local"); sxx = g("sxx")
    F = lp(g("load"), 20e3); w = (t > 100) & (t < 1100); lm = t[w][np.argmin(F[w])]; lk = t[w][np.argmin(np.gradient(F)[w])]
    for i, yg in enumerate(g("yg")):
        a = np.interp(yg, y[fin], arr[fin]); k0 = np.searchsorted(t, a - 20); ke = np.searchsorted(t, tle + 500)
        x = tau[i] * np.sign(tau[i][k0]); e = lp(eyy[i], 100e3); q = t < a - 60; e = e - (e[q].mean() if q.sum() > 50 else e[k0])
        raw = np.cumsum(e); raw -= raw[k0]; raw *= np.sign(raw[np.searchsorted(t, a + 100)])   # shape only: Cf is a factor
        kp = k0 + np.argmax(raw[k0:ke]); f = lp(x, 100e3); km = k0 + np.argmin(f[k0:kp + 1])
        d = lp(x, 20e3); w = (t > 400) & (t < 1000); kd = np.flatnonzero(w)[np.argmin(d[w])]
        w = (t > a + 60) & (t < tle + 100); pl = np.median(f[w]); kr = k0 + 20 + np.argmax(f[k0 + 20:] < pl + 0.01)
        low = np.convolve(d < pl - 0.02, np.ones(40), "full")[39:39 + len(t)] == 40; low &= t > tle + 100
        kl = np.argmax(low) if low.any() else None
        o = lp(x, 2e3); w = t > tle + 500; w[-300:] = False; ko = np.flatnonzero(w)[np.argmin(o[w])]
        j = np.abs(y - yg).argmin(); s = sl[:, j] - sl[k0, j]; k10 = np.searchsorted(s, 10.0); kend = np.searchsorted(t, 1500)
        ks = np.searchsorted(s, 0.95 * s[kend])
        rows.append(dict(meta, y=yg, arrival=a, pulse_end=t[kp], tau_min=t[km], mu_tau_min=f[km], mu_front=f[k0], mu_10um=f[k10],
                         mu_front_at_end=f[np.searchsorted(t, tle)], dip=t[kd], mu_dip=d[kd], overshoot=t[ko], mu_overshoot=o[ko],
                         plateau_reached=t[kr], mu_plateau=pl, second_drop=t[kl] if kl else np.nan, sxx_plateau=np.median(sxx[i][(t > a + 60) & (t < tle + 100)]) - sxx[i][k0],
                         load_knee=lk, load_min=lm, arrest=t[ks], mu_arrest=f[ks], fault_slip_um=s[kend], slip_at_tau_min_um=s[km], slip_at_pulse_end_um=s[kp], final=x[-1000:].mean()))
    kend = np.searchsorted(t, 1500); s5, n5 = smooth(st, 5), smooth(sn, 5)
    for j in np.flatnonzero(fin):
        k0 = np.searchsorted(t, arr[j]); s = sl[:, j] - sl[max(k0 - 20, 0), j]
        k10, ks = np.searchsorted(s, 10.0), np.searchsorted(s, 0.95 * s[kend])
        if ks - k10 < 10:
            continue
        kt = k10 + np.argmin(s5[k10:ks, j]); kn = k10 + np.argmin(n5[k10:ks, j])
        nodes.append(dict(meta, y=y[j], arrival=arr[j], arrest=t[ks], slip_um=s[kend], tau_10um=s5[k10, j], tau_min=t[kt], mu_tau_min=s5[kt, j], sn_10um=n5[k10, j],
                          sn_min=n5[kn, j], sn_start=n5[max(k0 - 30, 0), j]))
    return rows, nodes


if __name__ == "__main__":
    src = Path(sys.argv[1]); G, N = [], []
    for r in RUN_LIST:
        p = src / f"{r['run']}.npz"
        if p.exists():
            z = np.load(p)
            for n in sorted({int(k[2:k.index("__")]) for k in z.files}):
                a, b = measure(z, n, r); G += a; N += b
            print(r["run"], flush=True)
    pd.DataFrame(G).round(4).to_csv(HERE / "gauges.csv", index=False); pd.DataFrame(N).round(4).to_csv(HERE / "fault_nodes.csv.gz", index=False)
