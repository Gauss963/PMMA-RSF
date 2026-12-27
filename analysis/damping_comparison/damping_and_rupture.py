"""Does damping change the rupture, and what does the fault do while the block rings? 1 mm runs, every event.

Usage: damping_and_rupture.py [EXTRACT_DIR]      runs/TSxxxx/evN/data (arrivals.npz, load history) -> damping_and_rupture.csv;
with EXTRACT_DIR (../secondary_weakening/extract.py, all 36 runs) also late_slip.csv, late_slip_7MPa.npz
speed: front between 100 mm from both ends (full 100-400, short 200-300 mm). duration_us: first node to the far end. load_before: load / sigma_n
over 1 ms before the nucleation. zeta: damping ratio of the load swing, from its extremes 1 to 9 ms after the nucleation (low-pass 2 kHz).
late: mean slip after 1.25 ms (the main slip is over by then) as a share of the slip at 10 ms.
Every event starts from a new static equilibrium at rest: no vibration is carried over, only the slip and the stress it left.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np, pandas as pd, h5py
from scipy.signal import butter, find_peaks, sosfiltfilt
from runs import RUN_LIST
HERE = Path(__file__).resolve().parent; RUNS = HERE.parents[1] / "runs"
sys.path.insert(0, str(RUNS / "analysis-scripts")); from ts_run import early_patch  # noqa: E402


def one(r):
    rows = []; L = 500 if r["fault"] == "long" else 300; y0 = 0 if L == 500 else 100
    for n in range(1, 9):
        p = RUNS / r["run"] / f"ev{n}" / "data"
        if not (p / "simulation.h5").exists(): continue
        z = np.load(p / "arrivals.npz"); y, arr = z["y"], z["arr"]
        arr = np.where(early_patch(y, arr), np.nan, arr)
        with h5py.File(p / "simulation.h5") as h:
            g = h["interface_high_rate"]; ph = g["phase_id"][:] == 2; t = g["step_id"][:][ph] * h.attrs["dt"] * 1e3; c = [q.decode() for q in g["history_columns"][:]]; F = g["history"][:, c.index("shear_boundary_reaction")][ph].astype(float) / (L * r["sigma_n"])
        t0, t1 = np.nanmin(arr), np.nanmax(arr)
        x = sosfiltfilt(butter(4, 2e3, fs=1e3 / np.median(np.diff(t)), output="sos"), F); w = (t > t0 + 1) & (t < t0 + 9); xw = x[w]; e = np.sort(np.r_[find_peaks(xw, prominence=3e-4)[0], find_peaks(-xw, prominence=3e-4)[0]]); sw = np.abs(np.diff(xw[e])); m = sw > 6e-4; sw = sw[:np.argmin(m)] if not m.all() else sw
        s = np.polyfit(np.arange(len(sw)), np.log(sw), 1)[0] if len(sw) > 2 else np.nan; zeta = -s / np.hypot(np.pi, s); q = np.isfinite(arr) & (y > y0 + 100) & (y < y0 + L - 100)
        rows.append(dict(r, event=n, load_before=F[(t > t0 - 1) & (t < t0 - .02)].mean(), zeta=zeta, duration_us=1e3 * (t1 - t0), speed=1 / np.polyfit(y[q], arr[q], 1)[0], load_after=F[t > t[-1] - 2].mean()))
    return rows


def late(r):
    z = np.load(Path(sys.argv[1]) / f"{r['run']}.npz"); rows = []
    for n in range(3, 9): t, s = z[f"ev{n}__t"], z[f"ev{n}__slip"].mean(1); rows.append(dict(r, event=n, slip_um=s[-1], late=1 - s[np.searchsorted(t, 1.25)] / s[-1]))
    return rows, np.interp(np.arange(-.25, 9.95, .01), t, s) / r["sigma_n"]


if __name__ == "__main__":
    runs = [r for r in RUN_LIST if r["mesh_mm"] == 1]
    with ProcessPoolExecutor(4) as ex:
        D = pd.DataFrame([a for rows in ex.map(one, runs) for a in rows]); D.round(5).to_csv(HERE / "damping_and_rupture.csv", index=False)
        if len(sys.argv) > 1:
            res = list(ex.map(late, runs)); S = pd.DataFrame([a for rows, _ in res for a in rows]); S.round(5).to_csv(HERE / "late_slip.csv", index=False); np.savez_compressed(HERE / "late_slip_7MPa.npz", t=np.arange(-.25, 9.95, .01), **{f"{r['fault']}_{r['damping']}": s for r, (_, s) in zip(runs, res) if r["sigma_n"] == 7})
            print(S.groupby(["fault", "damping"]).late.agg(["min", "median", "max"]).round(3).to_string())
    q = D[D.event >= 3]; print(q.groupby(["fault", "sigma_n", "damping"])[["speed", "duration_us", "load_before", "load_after", "zeta"]].median().round(3).unstack().to_string())
