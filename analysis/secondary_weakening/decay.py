"""How fast the slow swing after an event dies out: period and damping ratio from successive extremes (three-point swings).
Usage: decay.py EXTRACT_DIR. Experiment: median rosette-1 trace of each test, low-pass 700 Hz. Model: load record, low-pass 2 kHz."""
from pathlib import Path
import sys
import numpy as np, h5py
from scipy.signal import find_peaks, butter, sosfiltfilt
from measure import lp
HERE = Path(__file__).parent


def extremes(t, x, prom):
    hi, lo = find_peaks(x, prominence=prom)[0], find_peaks(-x, prominence=prom)[0]; k = np.sort(np.r_[hi, lo]); return t[k], x[k]


def report(name, t, x, prom):
    te, xe = extremes(t, x, prom); sw = np.abs(np.diff(xe))
    if len(sw) < 2: print(name, "extremes", te.round(2), xe.round(3)); return
    r = sw[1:] / sw[:-1]; z = -np.log(r); z = z / np.hypot(np.pi, z)
    print(name, "| extremes ms", te.round(2)[:7], "| swings", sw.round(4)[:6], "| period", round(2 * np.diff(te).mean(), 2), "| zeta", z.round(2)[:5])


z = np.load(HERE.parent / "damping_comparison/experiment_traces.npz"); t = z["t"]
for e in ("T0244", "T0245", "T0242"):
    x = np.nanmedian(z[e] - np.nanmean(z[e][:, (t > -.6) & (t < -.1)], 1, keepdims=True), 0); k = np.isfinite(x) & (t > .6)
    report(e, t[k], sosfiltfilt(butter(4, 700, fs=2e5, output="sos"), x[k]), 0.004)
for r in ("TS0438", "TS0464", "TS0476", "TS0458", "TS0482"):
    q = np.load(Path(sys.argv[1]) / f"{r}.npz"); tt = q["ev8__t"]; x = lp(q["ev8__load"], 2e3); k = (tt > .7) & (tt < 9.5); report(r, tt[k], x[k], 0.004)
    for b in (1,):
        m = lp(q["ev8__tau"][2] * np.sign(q["ev8__tau"][2][250]), 700); print("   gauge 3, 700 Hz, level at", [(c, round(float(np.interp(c, tt, m)), 3)) for c in (1, 2, 3, 4, 5, 6, 8)])
sos = butter(4, (1500, 5000), "band", fs=1, output="sos") if False else None
for e, sn in (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94)):
    with h5py.File(f"/Volumes/Gauss-T7/Experiment/data/{e}/{e}ee.h5", "r", locking=False) as h:
        for r in h["runs"]:
            nm = h["runs"][r]["name"][()]; nm = nm.decode() if isinstance(nm, bytes) else str(nm)
            if "run3" not in nm.lower().replace("_", "").replace(" ", ""): continue
            ev = h["runs"][r]["events"]; q = {(1.5, 5): [], (5, 20): []}
            for k in list(ev)[:20]:
                w = ev[k].get("waveform/elsys")
                if w is None: continue
                ch = [c.decode() for c in w["channels"][:]]; fs = float(w["sample_rate"][()]); tw = w["time"][:]; tw = 1e3 * (tw - (ev[k]["event_time"][()] if abs(tw[0]) > 1 else 0)); m = (tw > tw[0] + 1) & (tw < tw[0] + 6)
                for i, c in enumerate(ch):
                    if c.endswith("_xy"):
                        x = w["data"][i].astype(float) / sn
                        for b in q: q[b].append(100 * sosfiltfilt(butter(4, np.array(b) * 1e3, "band", fs=fs, output="sos"), x)[m].std())
            print(e, "noise before the event, % of sigma_n:", {b: round(float(np.median(v)), 3) for b, v in q.items()}, "window from", round(tw[0], 1), "ms")
