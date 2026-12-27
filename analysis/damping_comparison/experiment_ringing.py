"""Post-rupture ringing and gauge records of the experiments (T0244, T0245, T0242, run 3), read only.

Writes experiment_ringing.csv (rms of tau / sigma_n per event, gauge, band and window after the front's arrival)
and experiment_traces.npz (low-passed sigma_xy / sigma_n of every event at rosette 1, on one time axis).
"""
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ringing import BANDS, WINDOWS, band_rms, lowpass

HERE = Path(__file__).parent
DATA = Path("/Volumes/Gauss-T7/Experiment/data")
rows, traces = [], {}
axis = np.arange(-1.0, 9.5, 0.005)      # ms after the arrival at the gauge
for exp, sn in (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94)):
    with h5py.File(DATA / exp / f"{exp}ee.h5", "r", locking=False) as h:
        name = lambda r: (lambda v: v.decode() if isinstance(v, bytes) else str(v))(h["runs"][r]["name"][()])
        run = [r for r in h["runs"] if "run3" in name(r).lower().replace("_", "").replace(" ", "")]
        print(exp, {r: name(r) for r in h["runs"]}, "->", run)
        events = h["runs"][run[0]]["events"]; keep = []
        for k in events:
            w = events[k].get("waveform/elsys")
            if w is None or "arrivals/sets/default/arrival_time" not in w:
                continue
            at = w["arrivals/sets/default/arrival_time"][:]
            ch = [c.decode() for c in w["channels"][:]]; fs = float(w["sample_rate"][()]); t = w["time"][:]
            for i, c in enumerate(ch):
                if not c.endswith("_xy") or not np.isfinite(at[i]):
                    continue
                x = w["data"][i].astype(float); ms = 1e3 * (t - at[i])
                for (band, win), v in band_rms(ms, x, fs, sn).items():
                    rows.append(dict(experiment=exp, sigma_n=sn, event=int(k.split("_")[-1]), channel=c, band=band, window=win, rms=v))
                if c.startswith("rosette_1"):
                    s = lowpass(x, 20e3, fs) / sn; keep.append(np.interp(axis, ms, s, left=np.nan, right=np.nan))
        traces[exp] = np.array(keep); print(exp, "events", len(events), "traces", len(keep), "fs", fs, "window ms", 1e3 * t[0], 1e3 * t[-1])
pd.DataFrame(rows).to_csv(HERE / "experiment_ringing.csv", index=False)
np.savez_compressed(HERE / "experiment_traces.npz", t=axis, **traces)
