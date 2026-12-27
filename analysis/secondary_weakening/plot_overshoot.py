"""Figures overshoot_timing, overshoot_depth and slip_rate_xt. Usage: plot_overshoot.py EXTRACT_DIR (after first_minimum.py)."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import plt, COL, RAMP, INK, MUTED, RULE, TWO, MM, marker, letters, save  # noqa: E402
HERE = Path(__file__).resolve().parent; M = pd.read_csv(HERE / "model_minimum.csv"); E = pd.read_csv(HERE / "experiment_minimum.csv")
W, X = np.load(HERE / "waveforms.npz"), np.load(HERE / "experiment_waveforms.npz"); t = W["t"]; REF = "solid + boundary"; NAME = {"long": "full", "short": "short"}
TESTS = (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94)); TC = dict(zip(("T0242", "T0245", "T0244"), RAMP["exp", "full"])); TM = {"T0244": "^", "T0245": "D", "T0242": "o"}
L = M[M.y < 0]; ev = E.groupby(["test", "sigma_n", "event"])[["rupture_ms", "minimum_ms", "period_ms", "ratio"]].median().reset_index()
LAB = {("exp", "full"): "experiment, full fault", ("sim", "full"): "simulation, full fault", ("sim", "short"): "simulation, short fault"}


def line(a, x, y, c, ext=None, **k):
    p = np.polyfit(x, y, 1); q = np.array([x.min(), x.max()]); a.plot(q, np.polyval(p, q), color=c, lw=0.8, **k)
    if ext is not None: q = np.array([ext, x.min()]); a.plot(q, np.polyval(p, q), color=c, lw=0.8, ls=(0, (3, 2)))
    return p


# ---- timing
fig, ax = plt.subplots(2, 3, figsize=(TWO, 118 * MM), constrained_layout=True); a = ax[0, 0]
for f, r in (("long", "TS0476"), ("short", "TS0482")):
    z = np.load(Path(sys.argv[1]) / f"{r}.npz"); q = L[(L.run == r)]; F = np.median([np.interp(t, z[f"ev{n}__t"], z[f"ev{n}__load"]) for n in q.event], 0); c = COL["sim", NAME[f]]; T, m = q.rupture_ms.median(), q.load_min_ms.median()
    a.plot(t, F, color=c); a.plot(m, np.interp(m, t, F), clip_on=False, zorder=5, ls="none", **marker("sim", NAME[f], 4.5))
    a.plot([T, T], [0.372, 0.398], color=c, lw=1); a.text(0.42, 0.392 if f == "long" else 0.379, f"{NAME[f]} {1e3 * T:.0f} µs", color=c, fontsize=6, va="center"); print(r, T, m)
a.text(0.42, 0.405, "front at the far end", fontsize=6, color=MUTED, va="center"); a.text(1.0, 0.178, "first minimum", fontsize=6, color=MUTED, va="center"); a.set(xlim=(-0.25, 3), ylim=(0.17, 0.41), xlabel="Time from nucleation (ms)", ylabel="Load / normal stress", title="Load record, 7 MPa")

a = ax[0, 1]; P = {k: L[(L.damping == REF) & (L.fault == k)].period_ms.median() for k in ("long", "short")}; pe = ev[ev.test == "T0242"].period_ms.iloc[0]
a.axhline(0, color=RULE, lw=0.5, zorder=0); a.plot(t / P["long"], W["TS0476"], color=COL["sim", "full"], lw=0.9); a.plot(t / P["short"], W["TS0482"], color=COL["sim", "short"], lw=0.9); a.plot(t / pe, X["T0242"], color=COL["exp", "full"], lw=1.2)
a.set(xlim=(-0.05, 2.1), ylim=(-0.6, 1.4), xlabel="Time from nucleation / swing period", ylabel="(τ − final) / (before − final)", title="Shear stress near mid-fault, 7 MPa")
for k, (c, s) in enumerate(((("exp", "full"), f"T0242, period {pe:.1f} ms"), (("sim", "full"), f"simulation, full, {P['long']:.2f} ms"), (("sim", "short"), f"simulation, short, {P['short']:.2f} ms"))):
    a.plot([0.72, 0.86], [1.3 - 0.13 * k] * 2, color=COL[c], lw=1.2); a.text(0.9, 1.3 - 0.13 * k, s, fontsize=6, va="center")

a = ax[0, 2]
for f in ("long", "short"):
    for d, al in (("none", 0.45), (REF, 1.0)):
        q = L[(L.fault == f) & (L.damping == d)]; k = marker("sim", NAME[f], 2.8, 0.6)
        if d == "none": k.update(mec=RAMP["sim", NAME[f]][3])
        a.plot(1e3 * q.rupture_ms, q.load_min_ms, ls="none", zorder=3, **k)
for d, sh in ((REF, 2), ("none", 3)):
    q = L[(L.fault == "long") & (L.damping == d)]; p = line(a, 1e3 * q.rupture_ms, q.load_min_ms, RAMP["sim", "full"][sh], ext=180); print(d, "model slope", p[0] * 1e3)
a.text(345, 0.852, "boundary\ndamping", fontsize=6, color=MUTED, va="center"); a.text(345, 0.892, "no damping", fontsize=6, color=MUTED, va="center"); a.text(212, 0.757, "short fault", fontsize=6); a.text(345, 0.832, "full fault", fontsize=6)
a.set(xlim=(170, 400), ylim=(0.74, 0.92), xlabel="Rupture duration (µs)", ylabel="First load minimum (ms)", title="Simulation, 2–8 MPa")

a = ax[1, 0]
for e, sn in TESTS:
    q = ev[ev.test == e]; a.plot(1e3 * q.rupture_ms, q.minimum_ms, TM[e], ms=2.8, color=TC[e], mec="white", mew=0.25, label=f"{e}, {sn} MPa")
q = ev[ev.test == "T0244"]; p = line(a, 1e3 * q.rupture_ms, q.minimum_ms, INK); print("T0244 slope", p[0] * 1e3, "all", np.polyfit(ev.rupture_ms, ev.minimum_ms, 1), len(ev))
a.text(790, 3.92, f"line: T0244,\nslope {p[0] * 1e3:.1f}", fontsize=6, ha="right", va="top"); a.legend(loc="upper left", handletextpad=0.2)
a.set(xlim=(170, 800), ylim=(3.4, 4.7), xlabel="Rupture duration (µs)", ylabel="Stress minimum (ms)", title="Experiment, full fault")

a = ax[1, 1]
for f in ("long", "short"):
    for d in ("none", REF):
        q = L[(L.fault == f) & (L.damping == d)].groupby("sigma_n").period_ms.median(); k = marker("sim", NAME[f])
        if d == "none": k.update(mec=RAMP["sim", NAME[f]][3], color=RAMP["sim", NAME[f]][3])
        a.plot(q.index, q, lw=0.8, **k); a.text(8.35, q.iloc[-1], "no damping" if d == "none" else "boundary\ndamping", fontsize=6, color=MUTED, va="center")
a.text(2, 1.013, "short fault", fontsize=6); a.text(2, 0.916, "full fault", fontsize=6)
a.set(xlim=(1.5, 10.8), ylim=(0.84, 1.04), xticks=(2, 4, 6, 8), xlabel="Normal stress (MPa)", ylabel="Period of the load swing (ms)", title="Simulation")

a = ax[1, 2]; q = L[L.damping == REF].assign(r=lambda d: d.load_min_ms / d.period_ms)
for f in ("long", "short"):
    s = q[q.fault == f].groupby("sigma_n").r.median(); a.plot(s.index, s, lw=0.8, **marker("sim", NAME[f]), label=LAB["sim", NAME[f]])
s = (ev.minimum_ms / ev.period_ms).groupby(ev.sigma_n).quantile([.25, .5, .75]).unstack(); a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], ls="none", elinewidth=0.7, **marker("exp", "full"), label=LAB["exp", "full"]); print(s)
a.set(xlim=(1.5, 8.5), ylim=(0.6, 1.1), xticks=(2, 4, 6, 8), xlabel="Normal stress (MPa)", ylabel="Time of the minimum / swing period", title="Minimum in units of the period"); a.legend(loc="lower left")
letters(ax.flat); save(fig, HERE / "overshoot_timing")

# ---- depth
fig, ax = plt.subplots(1, 3, figsize=(TWO, 62 * MM), constrained_layout=True); G = M[(M.y > 0) & (M.damping == REF)]; qs = lambda d: d.quantile([.25, .5, .75]).unstack()
for a, col in ((ax[0], "ratio"), (ax[2], "tp")):
    for e, sn in TESTS:
        s = qs(E[E.test == e].assign(tp=lambda d: d.minimum_ms / d.period_ms).groupby("y")[col]); a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], fmt=TM[e] + "-", ms=3.5, lw=0.8, elinewidth=0.6, color=TC[e], label=f"{e}, {sn} MPa")
    for f in ("long", "short"):
        s = qs(G[G.fault == f].assign(tp=lambda d: d.minimum_ms / d.period_ms).groupby("y")[col]); a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], lw=0.8, elinewidth=0.6, **marker("sim", NAME[f]), label=LAB["sim", NAME[f]].replace("fault", "fault, 2–8 MPa"))
    a.set(xlim=(60, 440), xticks=(100, 175, 250, 325, 400), xlabel="Position along the fault (mm)")
ax[0].set(ylim=(0, 0.45), ylabel="Overshoot / stress drop", title="Depth along the fault"); ax[2].set(ylim=(0, 1.8), ylabel="Time of the minimum / swing period", title="Time along the fault")
a = ax[1]; s = qs(E.groupby(["sigma_n", "event"]).ratio.median().groupby("sigma_n")); a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], ls="none", elinewidth=0.6, **marker("exp", "full"))
for f in ("long", "short"):
    s = G[G.fault == f].groupby("sigma_n").ratio.median(); a.plot(s.index, s, lw=0.8, **marker("sim", NAME[f]))
a.set(xlim=(1.5, 8.5), ylim=(0, 0.45), xticks=(2, 4, 6, 8), xlabel="Normal stress (MPa)", ylabel="Overshoot / stress drop", title="Median of the gauges")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=5, columnspacing=1.2); letters(ax); save(fig, HERE / "overshoot_depth")

# ---- slip rate over space and time: median of events 3 to 8, linear scale; wave speeds from the elastic constants of the runs
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
CP, CS, CR = 2.723, 1.668, 1.519   # mm/us: E 7.662 GPa, nu 0.2, rho 1148 kg/m3
SOFT = LinearSegmentedColormap.from_list("soft", ("#ffffff", "#e4e4e1", "#bdbdb9", "#8c8c88")); VMAX = 1.0
fig, ax = plt.subplots(1, 2, figsize=(TWO, 76 * MM), constrained_layout=True, sharey=True); grid = np.arange(-0.02, 1.2, 0.004)
for a, f, r, title in ((ax[0], "long", "TS0476", "Simulation, full fault, 7 MPa"), (ax[1], "short", "TS0482", "Simulation, short fault, 7 MPa")):
    z = np.load(Path(sys.argv[1]) / f"{r}.npz"); ns = sorted({int(k[2:k.index("__")]) for k in z.files}); y = z[f"ev{ns[0]}__y"]; V = []
    for n in ns:
        tt, v = z[f"ev{n}__t"], np.abs(z[f"ev{n}__v"]); k = np.searchsorted(tt, grid); V.append(np.stack([v[i:i + 4].mean(0) for i in k]))
    im = a.pcolormesh(grid, y, np.median(V, 0).T / 1e3, cmap=SOFT, vmin=0, vmax=VMAX, shading="nearest", rasterized=True)
    c = COL["sim", NAME[f]]; arr = np.median([z[f"ev{n}__arr"] for n in ns], 0); T = np.nanmax(arr); y0, y1 = (0, 500) if f == "long" else (100, 400); a.plot(arr, y, color=c, lw=1.4, zorder=5)
    m = L[L.run == r].load_min_ms.median(); a.plot([m, m], [y0, y1], color=c, lw=0.9, ls=(0, (4, 2)), zorder=5); a.text(m + 0.015, y1 - 6, "first load\nminimum", fontsize=6, va="top")
    for w, name, ls in ((CP, "$C_P$", "-"), (CS, "$C_S$", (0, (5, 1.5))), (CR, "$C_R$", (0, (1, 1.2)))):
        d = (y1 - y0) / w / 1e3; a.plot([T, T + d], [y1, y0], color=INK, lw=0.7, ls=ls, zorder=4)            # back from the far end
        a.plot([0, d], [y0, y1], color=INK, lw=0.7, ls=ls, zorder=4)                                         # forward from the nucleation
        a.annotate(name, (T + d, y0), xytext=(-1 if name != "$C_R$" else 1, -7), textcoords="offset points", fontsize=6, ha="left" if name == "$C_R$" else "right", va="center") if f == "short" else None
    a.set(xlim=(-0.02, 1.2), ylim=(0, 500), xlabel="Time from nucleation (ms)", title=title)
    if f == "short":
        for q, s in ((y0, 50), (y1, 450)): a.axhline(q, color=INK, lw=0.5); a.text(1.18, s if s < 100 else 425, "cut away", fontsize=6, color=MUTED, ha="right", va="center")
ax[0].set_ylabel("Position along the fault (mm)"); cb = fig.colorbar(im, ax=ax, ticks=(0, 0.5, 1), pad=0.01, aspect=30, extend="max"); cb.set_label("Slip rate (m s$^{-1}$)"); cb.outline.set_linewidth(0.5)
h = [plt.Line2D([], [], color=INK, lw=0.7, ls=ls, label=l) for l, ls in ((f"$C_P$ {1e3 * CP:.0f} m s$^{{-1}}$", "-"), (f"$C_S$ {1e3 * CS:.0f} m s$^{{-1}}$", (0, (5, 1.5))), (f"$C_R$ {1e3 * CR:.0f} m s$^{{-1}}$", (0, (1, 1.2))))]
ax[1].legend(handles=h, loc="center left", bbox_to_anchor=(0.0, 0.91), ncol=3, columnspacing=1.2, handlelength=2.2); letters(ax, dx=-0.09); save(fig, HERE / "slip_rate_xt")
