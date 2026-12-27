"""Tables and figures: effect of the short fault, of solid damping and of solid + boundary damping, against T0244, T0245, T0242.

Per run: median over the settled events (3 to the last; events 1 and 2 still carry the start from rest).
Definitions are those of the run notebooks and the experiment notebooks (runs/analysis-scripts, Experiment/data/T024x).
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from runs import DAMPINGS, RUN_LIST, SIGMAS

HERE = Path(__file__).parent; RUNS = HERE.parents[1] / "runs"; EXP = Path("/Volumes/Gauss-T7/Experiment/data")
INK, MUTED, RULE = "#191919", "#666666", "#b5b5b2"
COLOUR = dict(zip(DAMPINGS, ("#257de0", "#f47230", "#00b894"))); MARK = dict(zip(DAMPINGS, "osD"))
LABEL = {"none": "no damping", "solid": "solid damping", "solid + boundary": "solid + boundary damping"}
CS, CR = 1667.6, 1519.0
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "mathtext.default": "regular", "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5, "legend.frameon": False, "lines.linewidth": 1.4,
    "lines.markersize": 5, "pdf.fonttype": 42, "savefig.dpi": 300})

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


def curve(ax, fault, damping, key, open_=False, scale=1.0, **kw):
    s = S[(S.fault == fault) & (S.damping == damping) & (S.mesh_mm == 1.0)].sort_values("sigma_n")
    ax.plot(s.sigma_n, scale * s[key], color=COLOUR[damping], marker=MARK[damping], ls="--" if open_ else "-",
            mfc="white" if open_ else COLOUR[damping], mec=COLOUR[damping] if open_ else "white", mew=1.2 if open_ else 0.6, zorder=3, **kw)


def experiment(ax, key, scale=1.0):
    x = X[X.quantity == key]
    if len(x):
        ax.errorbar(x.sigma_n, scale * x["median"], yerr=scale * np.vstack([x["median"] - x.q25, x.q75 - x["median"]]), color=INK, marker="*", ms=9,
                    ls=":", lw=1.0, elinewidth=1.0, mec="white", mew=0.5, zorder=4)


def finish(fig, axes, handles, name):
    for ax, letter in zip(np.ravel(axes), "abcdefgh"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.grid(axis="y", color="#ececea", lw=0.6); ax.set_axisbelow(True)
    fig.legend(handles=handles, loc="outside upper center", ncols=3 if len(handles) == 6 else min(len(handles), 4))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}")
    plt.close(fig); print("saved", name)


line = lambda d, open_=False, text=None: mpl.lines.Line2D([], [], color=COLOUR[d], marker=MARK[d], ls="--" if open_ else "-", mfc="white" if open_ else COLOUR[d], mec=COLOUR[d] if open_ else "white", label=text or LABEL[d])
star = mpl.lines.Line2D([], [], color=INK, marker="*", ms=9, ls=":", lw=1, mec="white", label="experiment (median, IQR)")
PANELS = (("Cf_m_s", "Rupture speed (m/s)", 1), ("slip_mean_um", "Mean slip of an event (µm)", 1), ("mu_k", "Lowest load friction after the event", 1),
          ("overshoot_gauges", "Overshoot ratio, gauges", 1), ("overshoot_load", "Overshoot ratio, load record", 1),
          ("ring_low_early", "Ringing 1.5–5 kHz, rms $\\tau/\\sigma_n$ (%)", 100))


def six(name, draw, handles, exp):
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.8), layout="constrained"); fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08)
    for ax, (key, label, scale) in zip(axes.flat, PANELS):
        draw(ax, key, scale)
        if exp:
            experiment(ax, key, scale)
        ax.set_xlabel("Normal stress on the fault (MPa)"); ax.set_ylabel(label); ax.set_xticks(range(2, 9))
        if key == "Cf_m_s":
            for v, l in ((CR, "$C_R$"), (CS, "$C_s$")):
                ax.axhline(v, color=RULE, lw=0.8, zorder=1); ax.annotate(l, (1, v), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
        elif key.startswith("ring"):
            ax.set_yscale("log"); ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
        else:
            ax.set_ylim(bottom=0)
    finish(fig, axes, handles, name)


for fault in ("long", "short"):
    six(f"damping_{fault}_fault", lambda ax, k, c: [curve(ax, fault, d, k, scale=c) for d in DAMPINGS], [line(d) for d in DAMPINGS] + ([star] if fault == "long" else []), fault == "long")
two = ("none", "solid + boundary")
six("short_vs_long_fault", lambda ax, k, c: [curve(ax, f, d, k, open_=f == "short", scale=c) for d in two for f in ("long", "short")],
    [line(d, f == "short", f"{LABEL[d]}, {'500' if f == 'long' else '300'} mm fault") for d in two for f in ("long", "short")], False)

# ---- local rupture speed along the fault: slope of the arrivals over 30 mm, median of the settled events
SHADE = {2.0: "#9dc8f7", 4.0: "#519ced", 6.0: "#1b64be", 8.0: "#0e3d7e"}
fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8), layout="constrained", sharey=True); fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08)
local = []
for i, d in enumerate(two):
    for j, f in enumerate(("long", "short")):
        ax = axes[i, j]; pos = np.arange(20, 481, 5.0) if f == "long" else np.arange(115, 386, 5.0)
        for r in RUN_LIST:
            if (r["fault"], r["damping"], r["mesh_mm"]) != (f, d, 1.0):
                continue
            v = []
            for n in range(3, 9):
                z = np.load(RUNS / r["run"] / f"ev{n}" / "data" / "arrivals.npz"); ok = np.isfinite(z["arr"]); y, a = z["y"][ok], z["arr"][ok]
                fit = [np.polyfit(y[k], a[k], 1)[0] if (k := np.abs(y - p) <= 15).sum() > 4 else np.nan for p in pos]
                v.append(1 / np.array(fit))
            m = np.nanmedian(v, axis=0); m[(m <= 0) | (m > 6000)] = np.nan       # near the nucleation the front runs both ways
            local += [dict(run=r["run"], fault=f, damping=d, sigma_n=r["sigma_n"], y_mm=p, speed_m_s=q) for p, q in zip(pos, m)]
            if r["sigma_n"] in SHADE:
                ax.plot(pos, m, color=SHADE[r["sigma_n"]])
        for v_, l in ((CR, "$C_R$"), (CS, "$C_s$")):
            ax.axhline(v_, color=RULE, lw=0.8, zorder=1); ax.annotate(l, (1, v_), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
        ax.set_title(f"{'500' if f == 'long' else '300'} mm fault, {LABEL[d]}", fontsize=8, color=MUTED); ax.set_ylim(600, 3000); ax.set_xlim(0, 500)
        ax.set_xlabel("Position along the fault (mm)")
    axes[i, 0].set_ylabel("Local rupture speed (m/s)")
finish(fig, axes, [mpl.lines.Line2D([], [], color=c, label=f"{s:g} MPa") for s, c in SHADE.items()], "local_speed_along_fault")
local = pd.DataFrame(local); local.round(1).to_csv(HERE / "local_speed_along_fault.csv", index=False)

# ---- records at 7 MPa
Z = np.load(HERE / "model_traces.npz"); XT = np.load(HERE / "experiment_traces.npz"); t = Z["t"]
fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8), layout="constrained", sharex=True); fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08)
run = lambda f, d, s=7.0: S[(S.fault == f) & (S.damping == d) & (S.sigma_n == s) & (S.mesh_mm == 1)].run.iloc[0]
for col, f in enumerate(("long", "short")):
    for d in DAMPINGS:
        if f"{run(f, d)}_load" in Z:
            axes[0, col].plot(t, Z[f"{run(f, d)}_load"], color=COLOUR[d], lw=1.0); axes[1, col].plot(t, Z[f"{run(f, d)}_gauge"], color=COLOUR[d], lw=0.8)
    axes[0, col].set_title(f"{'500' if f == 'long' else '300'} mm fault, 7 MPa, last event", fontsize=8, color=MUTED)
    axes[1, col].set_xlabel("Time after the front (ms)")
e = XT["T0242"]; axes[1, 0].plot(XT["t"], np.nanmedian(e - np.nanmean(e[:, XT["t"] < -0.1], axis=1, keepdims=True), axis=0) + np.nanmean(Z[f"{run('long', 'none')}_gauge"][t < -0.1]), color=INK, lw=1.0, zorder=5)
axes[0, 0].set_ylabel("Load record / normal stress"); axes[1, 0].set_ylabel("Gauge shear stress / normal stress")
for r in axes:
    r[1].sharey(r[0])
finish(fig, axes, [mpl.lines.Line2D([], [], color=COLOUR[d], label=LABEL[d]) for d in DAMPINGS] + [mpl.lines.Line2D([], [], color=INK, label="T0242, 6.9 MPa: median of 20 events (c), level before set to the model's")], "records_7MPa")

# ---- mesh
fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), layout="constrained"); shade = {2.0: "#84b9f3", 6.0: "#257de0", 8.0: "#0e3d7e"}
for ax, key, label in zip(axes, ("Cf_m_s", "slip_mean_um", "overshoot_gauges"), ("Rupture speed (m/s)", "Mean slip (µm)", "Overshoot ratio, gauges")):
    for s, c in shade.items():
        for h in (1.0, 0.5):
            p = per_event[(per_event.fault == "long") & (per_event.damping == "none") & (per_event.sigma_n == s) & (per_event.mesh_mm == h)]
            ax.plot(p.event, p[key], color=c, marker="o" if h == 1 else "^", mfc=c if h == 1 else "white", mec=c, ls="-" if h == 1 else "--", lw=1.2)
    ax.set_xlabel("Event"); ax.set_ylabel(label); ax.set_xticks(range(2, 9))
finish(fig, axes, [mpl.lines.Line2D([], [], color=c, marker="o" if h == 1 else "^", mfc=c if h == 1 else "white", ls="-" if h == 1 else "--", label=f"{s:g} MPa, {h:g} mm mesh") for h in (1.0, 0.5) for s, c in shade.items()], "mesh_1_vs_0p5mm")
show = ["run", "events", "sigma_n", "Cf_m_s", "nucleation_y_mm", "slip_mean_um", "mu_s", "mu_k", "overshoot_gauges", "overshoot_load", "ring_low_early", "ring_high_early", "mu_at_10um", "mu_at_50um", "stress_drop_gauges_MPa"]
pd.set_option("display.width", 250); print(S[show].round(4).to_string(index=False)); print(X.pivot(index="quantity", columns="experiment", values="median").round(4))
