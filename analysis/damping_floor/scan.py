"""Boundary-damping scan at h = 4 mm (one event after a common event 1; new constants, 6.94 MPa, mu 0.614/0.354, D_c 9.3 um).
Usage: scan.py SCAN_DIR      reads SCAN_DIR/c<factor>/data/simulation.h5, writes scan.csv and traces.npz here."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, find_peaks
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "runs/analysis-scripts"))
import ts_run as T
_strain = T.gauge_strain


def gauge_strain(xy, U, xg, yg):          # h = 4 mm: the boxes at y = 175, 250 and 325 mm hold one row of nodes, no strain there
    return _strain(xy, U, xg, yg) if (xy[:, 1] <= yg).any() and (xy[:, 1] > yg).any() else (np.full(len(U), np.nan),) * 3


T.gauge_strain = gauge_strain; SRC = Path(sys.argv[1]); T.configure(SRC); rows, tr = [], {}
C = T.case(SRC)["friction"]; D = C["mu_s"] - C["mu_k"]
for d in sorted(SRC.glob("c[0-9]*"), key=lambda p: float(p.name[1:]) if p.is_dir() else -1):
    if not d.is_dir() or not (d / "data/simulation.h5").exists(): continue
    c = float(d.name[1:]); ev, g, cv = T.analyse_event(d / "data/simulation.h5"); t, mu = cv["t"], cv["mu_load"]; fs = 1e3 / np.median(np.diff(t))
    lp = lambda x, f: sosfiltfilt(butter(4, f, fs=fs, output="sos"), x); bp = lambda x: sosfiltfilt(butter(3, (1500, 5000), "band", fs=fs, output="sos"), x)
    end = ev["rupture_duration_us"] / 1e3; f = lp(mu, 2e3); w = (t > end) & (t < 10); k = np.sort(np.r_[find_peaks(f[w], prominence=2e-4)[0], find_peaks(-f[w], prominence=2e-4)[0]]); x = f[w][k]; tx = t[w][k]
    sw = np.abs(np.diff(x)); n = min(len(sw), 8); z = -np.polyfit(np.arange(n), np.log(sw[:n]), 1)[0] if n > 2 else np.nan; zeta = z / np.hypot(np.pi, z)
    before = np.median(mu[(t > -1) & (t < -0.05)]); settled = mu[t > t[-1] - 2].mean(); s = cv["slip_profile"][1]
    ring = {y: bp(q["tau"] / T_SN) for y, q in cv["gauges"].items() if np.isfinite(q["tau"]).all()} if (T_SN := ev["normal_stress_MPa"]) else {}
    r = lambda a, b: 100 * np.median([v[(t > a) & (t < b)].std() for v in ring.values()])
    rows.append(dict(boundary=c, vr_cs=ev["rupture_speed_cs"], nucleation_ms=ev["nucleation_ms"], front_at_end_us=1e3 * end, slip_um=s.mean(), before=before, settled=settled, lowest=f[(t > 0) & (t < 10)].min(),
        a=(before - C["mu_k"]) / D, b=(C["mu_k"] - settled) / D, period_ms=2 * np.diff(tx).mean() if len(tx) > 1 else np.nan, zeta=zeta, first_min_after_end_ms=tx[0] - end if len(tx) else np.nan,
        ring_2_4=r(2.3, 4.3), ring_6_9=r(6.3, 9.3), ring_10_13=r(10, 13), swing_first=sw[0] if len(sw) else np.nan, load_std_last2=100 * mu[t > t[-1] - 2].std(), last_ms=t[-1]))
    for y, q in cv["gauges"].items(): tr[f"c{c:g}_g{y:.0f}"] = np.interp(np.arange(-1, 12, .005), t, q["tau"] / T_SN)
    tr[f"c{c:g}_load"] = np.interp(np.arange(-1, 12, .005), t, mu)
pd.DataFrame(rows).round(5).to_csv(HERE / "scan.csv", index=False); np.savez_compressed(HERE / "traces.npz", t=np.arange(-1, 12, .005), **tr); print(pd.DataFrame(rows).round(4).T.to_string())
