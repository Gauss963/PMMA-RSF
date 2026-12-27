"""Figure: when the shear stress reaches its minimum, long against short fault. Usage: plot_minimum_timing.py EXTRACT_DIR
Needs gauges.csv, fault_nodes.csv.gz (measure.py) and ../damping_comparison/experiment_traces.npz. Writes minimum_timing.png/pdf."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from measure import lp

HERE = Path(__file__).parent; SRC = Path(sys.argv[1]); EXP = Path("/Volumes/Gauss-T7/Experiment/data/T0242/analysis")
INK, MUTED, RULE = "#191919", "#666666", "#b5b5b2"; COL = {"long": "#257de0", "short": "#f47230"}
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "mathtext.default": "regular", "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False, "lines.linewidth": 1.3, "pdf.fonttype": 42, "savefig.dpi": 300})
D = "solid + boundary"; RUN = {"long": "TS0476", "short": "TS0482"}
G = pd.read_csv(HERE / "gauges.csv"); G = G[(G.damping == D) & (G.mesh_mm == 1)]; N = pd.read_csv(HERE / "fault_nodes.csv.gz"); N = N[(N.damping == D) & (N.mesh_mm == 1)]
fig, ax = plt.subplots(3, 2, figsize=(7.2, 8.6), constrained_layout=True, height_ratios=(1, 1.05, 1.05))
RAMP = {"long": ("#0e3d7e", "#1b64be", "#257de0", "#519ced", "#84b9f3"), "short": ("#7a2f08", "#a84412", "#d1571c", "#f47230", "#f79a69", "#fac3a4")}


def traces(fault):
    z = np.load(SRC / f"{RUN[fault]}.npz"); ev = sorted({int(k[2:k.index("__")]) for k in z.files}); grid = np.arange(-200, 3000.0)
    out = {}
    for i, yg in enumerate(z[f"ev{ev[0]}__yg"]):
        rows = []
        for n in ev:
            t, x = z[f"ev{n}__t"] * 1e3, z[f"ev{n}__tau"][i]; rows.append(np.interp(grid, t, lp(x * np.sign(x[250]), 20e3)))
        out[yg] = np.median(rows, 0)
    return grid, out


TR = {}
for a, fault, title in zip(ax[0], ("long", "short"), ("Full fault, 500 mm", "Short fault, 300 mm (y 100–400)")):
    t, tr = TR[fault] = traces(fault); q = G[(G.fault == fault) & (G.sigma_n == 7)]
    ends = np.array([v[1500:1600].mean() for v in tr.values()]); lab = ends.copy(); o = np.argsort(lab)
    for k in range(1, len(o)):
        lab[o[k]] = max(lab[o[k]], lab[o[k - 1]] + 0.021)
    for c, (yg, v), l in zip(RAMP[fault], tr.items(), lab):
        a.plot(t, v, color=c, lw=1.1); a.text(1420, l, f"{yg:.0f} mm", fontsize=6.5, color=INK, va="center")
    for name, x in (("front at the\nfault end", q.front_at_end_us.median()), ("slip\nstops", q[q.y < 340].arrest.median())):
        a.axvline(x, color=MUTED, lw=0.7, ls=(0, (4, 3))); a.text(x + 8, 0.462, name, fontsize=6.5, color=MUTED, va="top")
    a.set(xlim=(-100, 1400), ylim=(0.06, 0.465), xlabel="Time from the nucleation (µs)", ylabel="τ at 1 mm / applied σn", title=title)

s = pd.read_csv(EXP / "local_slip_T0242_run3.csv").merge(pd.read_csv(EXP / "overshoot_T0242_run3.csv").drop_duplicates("event")[["event", "front_at_load_end_ms"]], on="event")
s["pe"] = 1e3 * (s.pulse_end_ms - s.front_at_load_end_ms); exp = s.groupby("x_mm").pe.median()
for a, fault in zip(ax[1], ("long", "short")):
    n = N[N.fault == fault].groupby("y")[["arrival", "arrest"]].median(); g = G[G.fault == fault].groupby("y")[["pulse_end", "dip", "arrival"]].quantile([.25, .5, .75]).unstack()
    a.plot(n.arrival, n.index, color=INK, lw=1.4, label="front"); k = n.index < (420 if fault == "long" else 340)
    a.plot(n.arrest[k], n.index[k], color=COL[fault], lw=1.6, label="slip stops (95 % of the slip)")
    for c, m, face, l in (("pulse_end", "o", "white", "pulse end from the strain"), ("dip", "v", COL[fault], "first stress minimum after the slip")):
        v = g[c]; a.errorbar(v[.5], v.index, xerr=[v[.5] - v[.25], v[.75] - v[.5]], fmt=m, ms=6, mfc=face, mec=COL[fault] if face == "white" else "white", color=COL[fault], elinewidth=0.8, label=l)
    end = G[G.fault == fault].front_at_end_us.median(); yend = 500 if fault == "long" else 400; y0 = 0 if fault == "long" else 100
    a.plot([end, end + (yend - y0) / 2.723], [yend, y0], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="P wave from the fault end")
    if fault == "long":
        a.plot(exp, exp.index, "s", ms=5, mfc="white", mec=MUTED, label="T0242: pulse end from the strain")
    else:
        for y in (0, 100, 400, 500):
            a.axhline(y, color=RULE, lw=0.5, zorder=0)
    lm = G[G.fault == fault].load_min.median(); a.plot(lm, -18, "^", color=INK, ms=6, clip_on=False, label="load record: first minimum", ls="none")
    a.set(xlim=(0, 1000), ylim=(-20, 505), xlabel="Time from the nucleation (µs)", ylabel="Position along the fault (mm)")
h, l = ax[1, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=3, title="c, d: medians and quartiles over σn 2 to 8 MPa, events 3 to 8", title_fontsize=7)

a = ax[2, 0]; q = G[G.sigma_n == 7]; arr = q.groupby(["fault", "y"]).arrival.median(); rel = np.arange(-60, 1300.0)
base = lambda f, y: np.interp(rel, TR[f][0] - arr[f, y], TR[f][1][y] - TR[f][1][y][:60].mean())
z = np.load(HERE.parent / "damping_comparison" / "experiment_traces.npz"); te = z["t"] * 1e3; x = z["T0242"]
x = np.nanmedian(x - np.nanmean(x[:, (te > -600) & (te < -100)], 1, keepdims=True), 0)
a.plot(te, x, color=INK, lw=1.4, label="T0242, 250 mm (6.94 MPa)"); a.plot(rel, base("long", 250.0), color=COL["long"], label="full fault, 250 mm (7 MPa)")
a.plot(rel, 0.5 * (base("short", 230.0) + base("short", 270.0)), color=COL["short"], label="short fault, mean of T3 and T4 (230, 270 mm)")
a.set(xlim=(-60, 1200), ylim=(-0.23, 0.13), xlabel="Time from the front at the gauge (µs)", ylabel="Change of τ / applied σn"); a.legend(loc="upper right")
a = ax[2, 1]
for fault, m in (("long", "o"), ("short", "s")):
    q = G[(G.fault == fault)]; q = q.assign(arrest=q.arrest.where(q.y < 340)).groupby("sigma_n")[["front_at_end_us", "arrest", "load_min"]].median()
    for c, ls, name in (("front_at_end_us", ":", "front at the fault end"), ("arrest", "-", "slip stops"), ("load_min", "--", "load: first minimum")):
        a.plot(q.index, q[c], ls=ls, marker=m, ms=4.5, mec="white", mew=0.5, color=COL[fault])
        if fault == "short":
            a.text(8.2, q[c].iloc[-1], name, fontsize=6.5, color=MUTED, va="center")
a.plot([], [], "o-", color=COL["long"], label="full fault"); a.plot([], [], "s-", color=COL["short"], label="short fault"); a.legend(loc="upper left", ncol=2)
a.set(xlim=(1.5, 11), ylim=(0, 1050), xticks=(2, 3, 4, 6, 7, 8), xlabel="Normal stress σn (MPa)", ylabel="Time from the nucleation (µs)")
for a, c in zip(ax.flat, "abcdef"):
    a.text(-0.13, 1.04, c, transform=a.transAxes, fontsize=9, fontweight="bold")
fig.savefig(HERE / "minimum_timing.png"); fig.savefig(HERE / "minimum_timing.pdf"); print(exp)
