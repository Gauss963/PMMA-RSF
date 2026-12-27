"""Three figures. Usage: plot_slip_weakening.py EXTRACT_DIR (after slip_weakening.py)
slip_weakening         full against short fault, simulation, 1 mm mesh: the first dip of the slip-weakening curve on the fault
gauge_jitter           why the curve at the 1 mm gauge is noisy at high normal stress (simulation)
experiment_lowest_tau  the lowest tau of the experiment: slip against normal stress, time against the S wave from the far end
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import plt, COL, RAMP, INK, MUTED, RULE, ONE, TWO, MM, marker, letters, save  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
HERE = Path(__file__).resolve().parent; SRC = Path(sys.argv[1]); EXP = Path("/Volumes/Gauss-T7/Experiment/data"); NAME = {"long": "full", "short": "short"}
G, O, B = RAMP["sim", "full"], RAMP["sim", "short"], RAMP["exp", "full"]; F, S = COL["sim", "full"], COL["sim", "short"]; DASH = (0, (3.5, 1.3))
D = pd.read_csv(HERE / "first_dip.csv"); D = D[(D.mesh_mm == 1) & (D.sigma_n >= 6)].assign(slip_n=lambda d: d.slip_um / d.sigma_n, rate_n=lambda d: d.slip_rate / d.sigma_n); J = pd.read_csv(HERE / "gauge_jitter.csv"); REF = "solid"


def key(a, items, **k):
    """Legend from (label, colour, line style or None, marker or None, filled)."""
    a.legend(handles=[Line2D([], [], color=c, ls=l or "none", lw=1, marker=m, ms=3.5, mec=c, mfc=c if fill else "white", mew=0.8, label=s) for s, c, l, m, fill in items], **(dict(handlelength=2.2, labelspacing=0.35, borderaxespad=0.2) | k))


# ---- full against short fault
fig, ax = plt.subplots(2, 2, figsize=(TWO, 125 * MM), constrained_layout=True); a = ax[0, 0]
for f, r in (("long", "TS0464"), ("short", "TS0470")):
    z = np.load(SRC / f"{r}.npz"); C = []; s = np.arange(11, 130.0)
    for n in range(3, 9):
        y, sl, sn, arr, t = (z[f"ev{n}__{k}"] for k in ("y", "slip", "sn_local", "arr", "t")); j = np.abs(y - 250).argmin(); k0 = np.searchsorted(t, arr[j] - .03); x = np.convolve(sn[:, j], np.ones(15) / 15, "same"); u = np.maximum.accumulate(sl[:, j] - sl[k0, j]); e = np.argmax(u); C.append(np.interp(s, u[k0:e], x[k0:e]))
    c = np.median(C, 0); c = 100 * (c / c[2] - 1); a.plot(s, c, color=COL["sim", NAME[f]], lw=1.2); q = D[(D.run == r) & D.y.between(247, 253)]; m = q.slip_um.median(); v = np.interp(m, s, c); a.plot(m, v, ls="none", zorder=5, **marker("sim", NAME[f], 5)); a.annotate(f"{m:.0f} µm", (m, v), xytext=(-6, -4) if f == "short" else (6, -4), textcoords="offset points", ha="right" if f == "short" else "left", va="top", fontsize=6); print(r, q.sigma_n.iloc[0], m)
a.axhline(0, color=RULE, lw=0.5, zorder=0); key(a, [("full fault, 500 mm", F, "-", "o", 0), ("short fault, 300 mm", S, "-", "s", 0)], loc="upper right"); a.set(xlim=(10, 130), ylim=(-9, 4), xlabel="Slip on the fault (µm)", ylabel="Change of τ after D$_c$ (%)", title="Slip-weakening curve past D$_c$ at 250 mm, 7 MPa")

a = ax[0, 1]
for f in ("long", "short"):
    q = D[(D.fault == f) & (D.damping == REF)]; g = q.groupby(q.y // 12.5 * 12.5 + 6.25)[["dip_us", "front_us"]].median(); w = g[(g.index > (125 if f == "long" else 165)) & (g.index < 290)]; a.plot(g.index, g.front_us, color=COL["sim", NAME[f]], lw=1.2); a.plot(w.index, w.dip_us, ls="none", **marker("sim", NAME[f], 3.5))
    v = g.front_us.loc[250:260].iloc[0], g.dip_us.loc[250:260].iloc[0]; x = 256.25 + (2 if f == "long" else -2); a.annotate("", (x, v[1] - 4), (x, v[0]), arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTED, shrinkA=0, shrinkB=0)); a.text(x + (4 if f == "long" else -4), 168 if f == "long" else 108, f"{v[1] - v[0]:.0f} µs", fontsize=6, ha="left" if f == "long" else "right", va="center")
key(a, [("full fault: dip", F, None, "o", 0), ("short fault: dip", S, None, "s", 0), ("full fault: rupture front", F, "-", None, 0), ("short fault: rupture front", S, "-", None, 0)], loc="upper left", ncol=2, columnspacing=1.2)
a.set(xlim=(100, 325), ylim=(0, 290), xlabel="Position along the fault (mm)", ylabel="Time from nucleation (µs)", title="Rupture front and first dip, 6–8 MPa")

a = ax[1, 0]
for f in ("long", "short"):
    q = D[(D.fault == f) & (D.damping == REF)]; g = q.groupby(q.y // 12.5 * 12.5 + 6.25).slip_n.quantile([.25, .5, .75]).unstack(); g = g[(g.index > (125 if f == "long" else 165)) & (g.index < 290)]; a.errorbar(g.index, g[.5], yerr=[g[.5] - g[.25], g[.75] - g[.5]], lw=0.8, elinewidth=0.6, **marker("sim", NAME[f], 3.5))
key(a, [("full fault", F, "-", "o", 0), ("short fault", S, "-", "s", 0)], loc="upper right"); a.set(xlim=(100, 325), ylim=(0, 14), xlabel="Position along the fault (mm)", ylabel="Slip at the dip / σ$_n$ (µm MPa$^{-1}$)", title="Slip at the first dip, 6–8 MPa")

a = ax[1, 1]; q = D[D.y.between(175, 290)]; b = q.groupby(["damping", "fault", q.y // 12.5])[["local_sn", "rate_n", "lag_us", "slip_n"]].median(); R = (b.xs("short", level="fault") / b.xs("long", level="fault")).groupby("damping").median(); print(R.round(2).to_string()); a.axhline(1, color=INK, lw=0.6)
for i, (d, mk, c) in enumerate((("none", "o", G[3]), ("solid", "D", G[2]), ("solid + boundary", "^", G[0]))):
    x = np.arange(4) + 0.17 * (i - 1); a.vlines(x, 1, R.loc[d], color=RULE, lw=0.8, zorder=1); a.plot(x, R.loc[d], ls="none", marker=mk, ms=4, color=INK if i == 1 else MUTED, mfc=(INK, "white")[i != 1], mew=0.8, zorder=3)
key(a, [("no damping", MUTED, None, "o", 0), ("solid damping (a–c)", INK, None, "D", 1), ("solid + boundary damping", MUTED, None, "^", 0)], loc="upper left"); a.set(xlim=(-0.5, 3.5), ylim=(0.4, 2), xticks=range(4), ylabel="Short fault / full fault", title="Why: ratios at the same position, 175–290 mm"); a.set_xticklabels(("local normal\nstress", "slip rate", "time from front\nto dip", "slip at\nthe dip")); a.tick_params(axis="x", length=0)
letters(ax.flat, dx=-0.11); save(fig, HERE / "slip_weakening")

# ---- jitter of the 1 mm gauges
fig, ax = plt.subplots(1, 2, figsize=(TWO * 0.72, 62 * MM), constrained_layout=True); a = ax[0]
for r, c, lw in (("TS0439", G[3], 0.6), ("TS0465", G[0], 1.0), ("fault", INK, 0.9)):
    z = np.load(SRC / f"{'TS0439' if r == 'fault' else r}.npz"); y, sl, arr, t, tau, st = (z[f"ev8__{k}"] for k in ("y", "slip", "arr", "t", "tau", "strength")); j = np.abs(y - 250).argmin(); k = np.searchsorted(t, arr[j] - .03); k0 = np.searchsorted(t, arr[j]) - 6 if r == "fault" else k; k1 = np.searchsorted(t, arr[j] + .12); x = st[:, j] if r == "fault" else tau[2] * np.sign(tau[2][250])
    a.plot((sl[:, j] - sl[k, j])[k0:k1], x[k0:k1], color=c, lw=lw, ls=DASH if r == "fault" else "-")
key(a, [("1 mm gauge, no damping", G[3], "-", None, 0), ("1 mm gauge, solid damping", G[0], "-", None, 0), ("on the fault", INK, DASH, None, 0)], loc="upper right"); a.set(xlim=(-2, 100), ylim=(0.18, 0.5), xlabel="Slip on the fault (µm)", ylabel="τ / σ$_n$", title="Full fault, 250 mm, 8 MPa")
a = ax[1]; q = J[J.fault == "long"]
for d, m, c, mk in (("none", 1.0, G[3], "o"), ("none", 0.5, G[2], "D"), ("solid", 1.0, G[0], "o")):
    s = q[(q.damping == d) & (q.mesh_mm == m)].groupby("sigma_n").jitter.median(); a.plot(s.index, s, marker=mk, ms=3.5, mfc="white", mec=c, color=c, lw=0.8)
key(a, [("no damping, 1 mm mesh", G[3], "-", "o", 0), ("no damping, 0.5 mm mesh", G[2], "-", "D", 0), ("solid damping, 1 mm mesh", G[0], "-", "o", 0)], loc="upper left"); a.set(xlim=(1.5, 8.5), ylim=(-0.01, 0.42), xticks=(2, 4, 6, 8), xlabel="Normal stress (MPa)", ylabel="Jitter above 100 kHz (% of σ$_n$)", title="1 mm gauges behind the front, full fault"); letters(ax); save(fig, HERE / "gauge_jitter")

# ---- experiment
E = []
for e, sn in (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94)):
    d = pd.read_csv(EXP / f"{e}/analysis/local_slip_{e}_run3.csv").merge(pd.read_csv(EXP / f"{e}/analysis/overshoot_{e}_run3.csv").drop_duplicates("event")[["event", "front_at_load_end_ms"]], on="event"); E.append(d.assign(sigma_n=sn))
E = pd.concat(E); fig, ax = plt.subplots(1, 2, figsize=(TWO * 0.72, 66 * MM), constrained_layout=True); a = ax[0]; GAUGES = [("gauge at 250 mm", B[1], None, "o", 1), ("gauge at 325 mm", B[2], None, "o", 1)]
for (x, q), c in zip(E.groupby("x_mm"), B[1:]):
    s = q.groupby("sigma_n").slip_at_tau_min_um.quantile([.25, .5, .75]).unstack(); a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], fmt="o", ms=3.5, color=c, elinewidth=0.7); a.plot([0, 8.5], [0, 8.5 * (s[.5] * s.index).sum() / (s.index.values ** 2).sum()], color=c, lw=0.7)
key(a, GAUGES + [("proportional to σ$_n$", MUTED, "-", None, 0)], loc="upper left"); a.set(xlim=(0, 9), ylim=(0, 85), xlabel="Normal stress (MPa)", ylabel="Slip at the lowest τ (µm)", title="Experiment, full fault")
a = ax[1]; a.plot([200, 900], [200, 900], color=INK, lw=0.7, ls=DASH)
for (x, sn), q in E.groupby(["x_mm", "sigma_n"]):
    lo = 1e3 * (q.tau_min_ms - q.front_at_load_end_ms); s = 1e3 * (q.front_at_leading_edge_ms - q.front_at_load_end_ms) + (500 - x) / 1.4; m, n = s.quantile([.25, .5, .75]).values, lo.quantile([.25, .5, .75]).values; a.errorbar(m[1], n[1], xerr=[[m[1] - m[0]], [m[2] - m[1]]], yerr=[[n[1] - n[0]], [n[2] - n[1]]], marker={2.78: "^", 4.86: "D", 6.94: "o"}[sn], ms=4, color=B[1] if x == 250 else B[2], elinewidth=0.6)
key(a, [("6.94 MPa", INK, None, "o", 1), ("4.86 MPa", INK, None, "D", 1), ("2.78 MPa", INK, None, "^", 1), ("250 mm", B[1], "-", None, 1), ("325 mm", B[2], "-", None, 1), ("same time", INK, DASH, None, 1)], loc="upper left", ncol=2, columnspacing=1); a.set(xlim=(250, 900), ylim=(250, 1250), xlabel="S wave back from the far end (µs)", ylabel="Time of the lowest τ (µs)", title="Experiment, V$_S$ 1,400 m s$^{-1}$"); letters(ax); save(fig, HERE / "experiment_lowest_tau")
