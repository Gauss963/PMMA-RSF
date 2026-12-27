"""Ringing, gauge records and the friction-slip curves of the model runs, taken from the simulation files.

Reads each run with runs/analysis-scripts/ts_run.py (set TS_CACHE to reuse its results) and writes
model_ringing.csv, model_events.csv and model_traces.npz. Then run compare_damping.py for tables and figures.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).parent; RUNS = HERE.parents[1] / "runs"
sys.path[:0] = [str(HERE), str(RUNS / "analysis-scripts")]
import ts_run
from ringing import band_rms, lowpass
from runs import RUN_LIST

axis = np.arange(-1.0, 9.5, 0.005)      # ms after the front's arrival at the gauge
ring, extra, traces = [], [], {}
for r in RUN_LIST:
    d = RUNS / r["run"]
    if not (d / "analysis" / f"events_{r['run']}.csv").exists():
        print("no analysis yet:", r["run"]); continue
    ts_run.configure(d); E, G, cur = ts_run.analyse_run(d); mid = ts_run.ROSETTES[0]
    last = int(E.index.max())
    for n in E.index:
        cv = cur[n]
        if not cv.get("gauges"):
            continue
        t = cv["t"]; fs = 1e3 / np.median(np.diff(t)); y, s = cv["slip_profile"]
        trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(y)) / (y[-1] - y[0]))
        row = dict(run=r["run"], event=n, slip_mean_um=trap(s), slip_min_um=s.min(), slip_max_um=s.max())
        at = G[G.event == n].set_index("gauge_y_mm")["arrival_ms"]; drop = []
        for yg, g in cv["gauges"].items():
            for (band, win), v in band_rms(t - at[yg], g["tau"], fs, r["sigma_n"]).items():
                ring.append(dict(run=r["run"], event=n, gauge_y_mm=yg, band=band, window=win, rms=v))
            if yg in ts_run.ROSETTES:       # friction against slip on the fault, from D_c on: 10 to 50 um
                fs_ = np.maximum.accumulate(g["fault_slip"][g["i_pre"]:]); mu = g["mu_fault"][g["i_pre"]:]
                a, b = np.searchsorted(fs_, (10.0, 50.0))
                if b < len(mu):
                    drop.append((mu[a], mu[b]))
            if yg == mid and n == last:
                traces[f"{r['run']}_gauge"] = np.interp(axis, t - at[yg], lowpass(g["tau"], 20e3, fs) / r["sigma_n"], left=np.nan, right=np.nan)
        if drop:
            row.update(mu_at_10um=np.mean([d_[0] for d_ in drop]), mu_at_50um=np.mean([d_[1] for d_ in drop]))
        extra.append(row)
        if n == last:
            traces[f"{r['run']}_load"] = np.interp(axis, t, cv["mu_load"], left=np.nan, right=np.nan)
            traces[f"{r['run']}_slip"] = np.vstack([y, s])
    print(r["run"], "events", len(E), flush=True)
pd.DataFrame(ring).to_csv(HERE / "model_ringing.csv", index=False)
pd.DataFrame(extra).to_csv(HERE / "model_events.csv", index=False)
np.savez_compressed(HERE / "model_traces.npz", t=axis, **traces)
