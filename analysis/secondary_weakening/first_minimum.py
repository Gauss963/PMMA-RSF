"""First minimum of the overshoot in every event, model and experiment: time, depth, and the period of the swing after it.

Usage: first_minimum.py EXTRACT_DIR
model_minimum.csv       events x (load record and gauges). minimum_ms: lowest point (low-pass 2 kHz) 0.4 to 1.6 ms after the
                        nucleation, i.e. within one swing (gauges can have their lowest point in the second dip); load_min_ms: the same for the load record at 20 kHz, first minimum before 1.1 ms (measure.py).
                        final: mean over 7.5 to 9.5 ms. ratio = (final - minimum) / (before - final).
                        period_ms: strongest line of the load record's spectrum, 1 to 9.5 ms.
experiment_minimum.csv  events x gauges of T0244, T0245, T0242 (run 3) from the overshoot tables of the experiment folder (read
                        only). Nucleation = the front extrapolated to the loading end; period_ms: from the first to the second
                        trough at rosette 1 (low-pass 700 Hz), median of the test. Unpublished: not in git.
waveforms.npz, experiment_waveforms.npz (not in git)
                        (tau - final) / (before - final) near mid-fault at 7 MPa against the time from the nucleation.
rupture_ms = nucleation to the front at the far end. All times in ms from the nucleation.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from measure import RUN_LIST, lp
HERE = Path(__file__).resolve().parent; SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else None; EXP = Path("/Volumes/Gauss-T7/Experiment/data")
TESTS = {"T0244": 2.78, "T0245": 4.86, "T0242": 6.94}; NEAR_MID = {"long": (250.0,), "short": (230.0, 270.0)}


def model(r):
    z = np.load(SRC / f"{r['run']}.npz"); rows, waves = [], []
    for n in sorted({int(k[2:k.index("__")]) for k in z.files}):
        g = lambda k: z[f"ev{n}__{k}"]; t, tle, y, arr, tau = g("t"), float(g("tle")), g("y"), g("arr"), g("tau"); F = g("load"); fin = np.isfinite(arr)
        x = lp(F, 3e3); q = (t > 1) & (t < 9.5); f = np.fft.rfftfreq(2 ** 17, 1e-3); m = (f > .3) & (f < 3)
        P = 1 / f[m][np.argmax(np.abs(np.fft.rfft((x[q] - x[q].mean()) * np.hanning(q.sum()), 2 ** 17))[m])]
        L = lp(F, 20e3); w = np.flatnonzero((t > .1) & (t < 1.1)); lm = t[w[np.argmin(L[w])]]; mid = []
        for i, yg in [(-1, -1.0)] + list(enumerate(g("yg"))):
            s = F if i < 0 else tau[i] * np.sign(tau[i][250]); a = 0.0 if i < 0 else np.interp(yg, y[fin], arr[fin])
            b, e = s[(t > -.29) & (t < max(a - .15, -.02))].mean(), s[(t > 7.5) & (t < 9.5)].mean(); l = lp(s, 2e3); w = np.flatnonzero((t > .4) & (t < 1.6)); k = w[np.argmin(l[w])]
            rows.append(dict(r, event=n, y=yg, rupture_ms=tle, minimum_ms=t[k], load_min_ms=lm, period_ms=P, before=b, final=e, ratio=(e - l[k]) / (b - e)))
            if yg in NEAR_MID[r["fault"]]: mid.append((lp(s, 5e3) - e) / (b - e))
        waves.append(np.interp(np.arange(-.25, 9.5, .005), t, np.mean(mid, 0)))
    return rows, np.median(waves, 0)


def experiment():
    z = np.load(HERE.parent / "damping_comparison/experiment_traces.npz"); t = z["t"]; out, wave = [], {}
    for e, sn in TESTS.items():
        P = []
        for x in z[e]:
            k = np.isfinite(x) & (t > .6)
            if k.sum() < 1000: continue
            s = sosfiltfilt(butter(4, 700, fs=2e5, output="sos"), x[k]); lo = find_peaks(-s, prominence=.006, distance=300)[0]
            if len(lo) > 1: P.append(np.diff(t[k][lo[:2]])[0])
        d = pd.read_csv(EXP / f"{e}/analysis/overshoot_{e}_run3.csv").merge(pd.read_csv(EXP / f"{e}/analysis/overshoot_timing_{e}_run3.csv")[["event", "gauge", "front_ms", "front_at_far_end_ms"]], on=["event", "gauge"])
        t0 = d.front_at_load_end_ms
        out.append(pd.DataFrame(dict(test=e, sigma_n=sn, event=d.event, gauge=d.gauge, y=d.x_mm, rupture_ms=d.front_at_far_end_ms - t0, minimum_ms=d.minimum_time_ms - t0, period_ms=np.median(P), before=d.before / sn, final=d.final / sn, ratio=d.overshoot_ratio)))
        q = d[d.gauge == "rosette_1"]; shift = (q.front_ms - q.front_at_load_end_ms).median(); X = z[e]; b = np.nanmean(X[:, (t > -.6) & (t < -.1)], 1, keepdims=True)
        fin = np.nanmean(X[:, (t > 9.4 - np.median(P)) & (t < 9.4)], 1, keepdims=True); wave[e] = np.interp(np.arange(-.25, 9.5, .005), t + shift, np.nanmedian((X - fin) / (b - fin), 0), right=np.nan)   # final: mean over one period
    return pd.concat(out), wave


if __name__ == "__main__":
    runs = [r for r in RUN_LIST if r["mesh_mm"] == 1]
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(model, runs))
    M = pd.DataFrame([a for rows, _ in res for a in rows]); M.round(5).to_csv(HERE / "model_minimum.csv", index=False)
    E, wave = experiment(); E.round(5).to_csv(HERE / "experiment_minimum.csv", index=False)
    np.savez_compressed(HERE / "experiment_waveforms.npz", t=np.arange(-.25, 9.5, .005), **wave); np.savez_compressed(HERE / "waveforms.npz", t=np.arange(-.25, 9.5, .005), **{r["run"]: w for r, (_, w) in zip(runs, res)})
    L = M[M.y < 0]; print(L.groupby(["damping", "fault"])[["rupture_ms", "minimum_ms", "load_min_ms", "period_ms", "ratio"]].median().round(3).to_string())
    print(M[(M.y > 0) & (M.damping == "solid + boundary")].groupby(["fault", "y"])[["minimum_ms", "ratio"]].median().round(3).to_string()); print(E.groupby("test")[["rupture_ms", "minimum_ms", "period_ms", "ratio"]].median().round(3).to_string())
