"""Early records (nucleation -0.3 ... +TAIL ms) of every settled event (3 to 8) of the long- and short-fault runs.

Usage: extract.py OUT_DIR TSxxxx [TSxxxx ...]      reads runs/TSxxxx/evN/data/simulation.h5, writes OUT_DIR/TSxxxx.npz
Per event: gauge stresses at 1 mm from the fault (tau, change of sigma_xx, eps_yy), and on every fault node the
friction strength (= shear traction while it slides), the local normal stress, the slip rate and the slip.
"""
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runs/analysis-scripts"))
import ts_run as T

LEAD, TAIL = 0.3, 10.0   # ms


def one(h5):
    y, arr = T.arrivals(h5); arr = np.where(T.early_patch(y, arr), np.nan, arr); fin = np.isfinite(arr)
    if not fin.any():
        return None
    t0, tle = np.nanmin(arr), np.nanmax(arr); out = {}
    with h5py.File(h5, "r") as f:
        g, sh, t = T._shear(f); sn = T.fault_sigma_n(float(f.attrs["normal_stress"]))
        a, b = np.searchsorted(t, (t0 - LEAD, t0 + TAIL)); s = slice(sh[0] + a, sh[0] + b); t = t[a:b] - t0
        m = f["interface/master_nodes"][:]; yf = f["moving/coords"][:, 1][m].astype(float); o = np.argsort(yf)
        fs = g["friction_strength"][s][:, o].astype(float); fc = g["friction_coefficient"][s][:, o].astype(float)
        v = g["slip_rate"][s][:, o]; sl = g["cumulative_slip"][s][:, o].astype(float) * 1e3
        cols = [c.decode() for c in g["history_columns"][:]]
        F = g["history"][s][:, cols.index("shear_boundary_reaction")].astype(float)
        nm = int(g.attrs["gauge_node_count_moving"]); gn = g["gauge_nodes"][:nm]
        xy = f["moving/coords"][:][gn].astype(float); U = g["gauge_displacement"][s][:, :nm].astype(float)
        lam = T.E * T.NU / ((1 + T.NU) * (1 - 2 * T.NU)); G = T.E / (2 * (1 + T.NU)); yg, tau, sxx, eyy = [], [], [], []
        for box in g["gauge_boxes"][:]:
            c = 0.5 * (box[2] + box[3]); k = (xy[:, 1] >= box[2]) & (xy[:, 1] <= box[3])
            ex, ey, gx = T.gauge_strain(xy[k], U[:, k], T.X_GAUGE, c)
            yg.append(c); tau.append(G * gx); sxx.append((lam + 2 * G) * ex + lam * ey); eyy.append(ey)
    out.update(t=t, yg=np.array(yg), tau=np.array(tau) / sn, sxx=np.array(sxx) / sn, eyy=np.array(eyy), y=yf[o],
               arr=arr - t0, tle=tle - t0, strength=(fs / sn).astype("f4"), sn_local=(fs / fc / sn).astype("f4"),
               v=v, slip=(sl - sl[0]).astype("f4"), load=F / (T.FAULT_LENGTH_MM * sn), sn=sn, cs=T.CS)
    return out


if __name__ == "__main__":
    dst = Path(sys.argv[1]); dst.mkdir(parents=True, exist_ok=True)
    for r in sys.argv[2:]:
        T.configure(ROOT / "runs" / r); res = {}
        for n, h5 in T.events(ROOT / "runs" / r):
            if n >= 3 and (d := one(h5)):
                res.update({f"ev{n}__{k}": v for k, v in d.items()})
        np.savez(dst / f"{r}.npz", **res); print(r, "done", flush=True)
