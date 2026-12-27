"""Tables (figures: plot_figures.py): effect of the short fault, of solid damping and of solid + boundary damping, against T0244, T0245, T0242.

Per run: median over the settled events (3 to the last; events 1 and 2 still carry the start from rest).
Definitions are those of the run notebooks and the experiment notebooks (runs/analysis-scripts, Experiment/data/T024x).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from runs import RUN_LIST

HERE = Path(__file__).parent; RUNS = HERE.parents[1] / "runs"; EXP = Path("/Volumes/Gauss-T7/Experiment/data")
# ---- tables
ring = pd.read_csv(HERE / "model_ringing.csv"); extra = pd.read_csv(HERE / "model_events.csv").set_index(["run", "event"])
per_event = []
for r in RUN_LIST:
    d = RUNS / r["run"] / "analysis"; f = lambda k: pd.read_csv(d / f"{k}_{r['run']}.csv")
    if not (d / f"overshoot_{r['run']}.csv").exists():
        print("missing", r["run"]); continue
    ev, fr, sp, ov, ga = (f(k).set_index("event") for k in ("events", "friction", "rupture_speed", "overshoot", "gauges"))
    for n in sp.index:
        w = ring[(ring.run == r["run"]) & (ring.event == n)].groupby(["band", "window"]).rms.median()
        o = ov.loc[[n]]; g = ga.loc[[n]]
        per_event.append(dict(r, event=n, Cf_m_s=sp.Cf_m_s[n], front_speed_m_s=ev.rupture_speed_m_s[n], nucleation_y_mm=ev.nucleation_y_mm[n],
            slip_mean_um=extra.slip_mean_um[(r["run"], n)], mu_s=fr.mu_s[n], mu_k=fr.mu_k[n], mu_drop=fr.mu_s[n] - fr.mu_k[n],
            stress_drop_gauges_MPa=o["drop"].median(), overshoot_gauges=o.overshoot_ratio.median(), overshoot_load=o.load_overshoot_ratio.iloc[0],
            load_drop_MPa=(o.load_before - o.load_final).iloc[0], slip_at_leading_end_um=g.slip_at_leading_end_um.median(),
            slip_at_pulse_end_um=g.slip_at_pulse_end_um.median(), sigma_n_ratio_pulse_end=g.local_sigma_n_ratio_at_pulse_end.median(),
            mu_at_10um=extra.mu_at_10um.get((r["run"], n)), mu_at_50um=extra.mu_at_50um.get((r["run"], n)),
            platen_step_mm=ev.platen_step_mm[n], ring_low_early=w.get(("1.5-5 kHz", "2.3-4.3 ms")), ring_low_late=w.get(("1.5-5 kHz", "6.3-9.3 ms")),
            ring_high_early=w.get(("5-20 kHz", "2.3-4.3 ms"))))
per_event = pd.DataFrame(per_event); per_event.to_csv(HERE / "events_all_runs.csv", index=False)
keys = ["run", "fault", "damping", "sigma_n", "mesh_mm"]
settled = per_event[per_event.event >= 3]
S = settled.groupby(keys).median(numeric_only=True).drop(columns="event"); S["events"] = settled.groupby(keys).size()
lo, hi = (settled.groupby(keys).quantile(q, numeric_only=True) for q in (0.25, 0.75))
S = S.reset_index().sort_values(["mesh_mm", "fault", "damping", "sigma_n"], ascending=[False, True, True, True])
S.round(5).to_csv(HERE / "summary_model.csv", index=False)
er = pd.read_csv(HERE / "experiment_ringing.csv"); X = []
for exp, sn in (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94)):
    f = lambda k: pd.read_csv(EXP / exp / "analysis" / f"{k}_{exp}_run3.csv")
    sp, fr, ov, ls = f("rupture_speed"), f("friction"), f("overshoot"), f("local_slip")
    e = er[er.experiment == exp].groupby(["event", "band", "window"]).rms.median().unstack([1, 2])
    q = dict(Cf_m_s=sp.Cf_m_s, mu_s=fr.mu_s, mu_k=fr.mu_k, mu_drop=fr.mu_s - fr.mu_k, overshoot_gauges=ov.groupby("event").overshoot_ratio.median(),
             overshoot_load=ov.groupby("event").load_overshoot_ratio.first(), slip_at_leading_end_um=ls.groupby("event").slip_at_leading_edge_um.median(),
             slip_at_pulse_end_um=ls.groupby("event").slip_um.median(), stress_drop_gauges_MPa=ov.groupby("event")["drop"].median(),
             ring_low_early=e[("1.5-5 kHz", "2.3-4.3 ms")], ring_low_late=e[("1.5-5 kHz", "6.3-9.3 ms")], ring_high_early=e[("5-20 kHz", "2.3-4.3 ms")])
    X += [dict(experiment=exp, sigma_n=sn, quantity=k, median=v.median(), q25=v.quantile(.25), q75=v.quantile(.75), n=int(v.notna().sum())) for k, v in q.items()]
X = pd.DataFrame(X); X.to_csv(HERE / "summary_experiment.csv", index=False)

# ---- local rupture speed along the fault: slope of the arrivals over 30 mm, median of the settled events
local = []
for r in RUN_LIST:
    if r["mesh_mm"] != 1: continue
    pos = np.arange(20, 481, 5.0) if r["fault"] == "long" else np.arange(115, 386, 5.0); v = []
    for n in range(3, 9):
        z = np.load(RUNS / r["run"] / f"ev{n}" / "data" / "arrivals.npz"); ok = np.isfinite(z["arr"]); y, a = z["y"][ok], z["arr"][ok]
        v.append(1 / np.array([np.polyfit(y[k], a[k], 1)[0] if (k := np.abs(y - p) <= 15).sum() > 4 else np.nan for p in pos]))
    m = np.nanmedian(v, axis=0); m[(m <= 0) | (m > 6000)] = np.nan       # near the nucleation the front runs both ways
    local += [dict(run=r["run"], fault=r["fault"], damping=r["damping"], sigma_n=r["sigma_n"], y_mm=p, speed_m_s=q) for p, q in zip(pos, m)]
pd.DataFrame(local).round(1).to_csv(HERE / "local_speed_along_fault.csv", index=False)
show = ["run", "events", "sigma_n", "Cf_m_s", "slip_mean_um", "mu_s", "mu_k", "overshoot_gauges", "overshoot_load", "ring_low_early", "stress_drop_gauges_MPa"]
pd.set_option("display.width", 250); print(S[show].round(4).to_string(index=False)); print(X.pivot(index="quantity", columns="experiment", values="median").round(4))
