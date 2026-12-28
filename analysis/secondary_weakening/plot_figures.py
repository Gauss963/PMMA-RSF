"""All figures of this folder. Usage: plot_figures.py EXTRACT_DIR [figure ...]   (order of the scripts before it: README.md)
Simulations: solid + boundary damping, 1 mm mesh, TS0472-TS0483 (README.md).
Every figure has two columns and panels of one size; colours, markers and legends come from ../figstyle.py."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figstyle import COL, RAMP, INK, MUTED, RULE, plt, panels, key, marker, letters, save  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from measure import lp  # noqa: E402
HERE = Path(__file__).resolve().parent; SRC = Path(sys.argv[1]); EXP = Path("/Volumes/Gauss-T7/Experiment/data"); NAME = {"long": "full", "short": "short"}
F, S = COL["sim", "full"], COL["sim", "short"]; B = RAMP["exp", "full"]; DASH, DOT = (0, (3.5, 1.3)), (0, (1, 1.2))
CP, CS, CR = 2.723, 1.668, 1.519                                           # mm/us, all runs used here
RUN = {"long": "TS0476", "short": "TS0482"}      # 7 MPa, solid + boundary damping
TESTS = (("T0242", 6.94, "o", B[0]), ("T0245", 4.86, "D", B[1]), ("T0244", 2.78, "^", B[2]))
FULL, SHORT = ("simulation, full fault", F, "-", "o", 0), ("simulation, short fault", S, "-", "s", 0)
KEYT = [(f"experiment {e}, {sn} MPa", c, None, m, 1) for e, sn, m, c in TESTS]; NUC, POS, SIG = "Time from nucleation (µs)", "Position along the fault (mm)", "Normal stress (MPa)"
load = lambda r: np.load(SRC / f"{r}.npz"); events = lambda z: sorted({int(k[2:k.index("__")]) for k in z.files}); med = lambda q, by, c: q.groupby(by)[c].quantile([.25, .5, .75]).unstack()


def bars(a, s, **k):
    a.errorbar(s.index, s[.5], yerr=[s[.5] - s[.25], s[.75] - s[.5]], elinewidth=0.6, **k)


def slip_rate_xt():
    fig, ax = panels(1); grid = np.arange(-0.02, 1.0, 0.004); soft = LinearSegmentedColormap.from_list("soft", ("#ffffff", "#e4e4e1", "#bdbdb9", "#8c8c88")); M = pd.read_csv(HERE / "model_minimum.csv")
    for a, f, title in zip(ax[0], ("long", "short"), ("Full fault, 7 MPa", "Short fault, 7 MPa")):
        z = load(RUN[f]); ns = events(z); y = z["ev8__y"]; c = COL["sim", NAME[f]]; y0, y1 = (0, 500) if f == "long" else (100, 400)
        V = [np.stack([np.abs(z[f"ev{n}__v"][i:i + 4]).mean(0) for i in np.searchsorted(z[f"ev{n}__t"], grid)]) for n in ns]; im = a.pcolormesh(1e3 * grid, y, np.median(V, 0).T / 1e3, cmap=soft, vmin=0, vmax=1, shading="nearest", rasterized=True)
        arr = 1e3 * np.median([z[f"ev{n}__arr"] for n in ns], 0); T = np.nanmax(arr); a.plot(arr, y, color=c, lw=1.4, zorder=5); m = 1e3 * M[(M.run == RUN[f]) & (M.y < 0)].load_min_ms.median(); a.plot([m, m], [y0, y1], color=c, lw=1, ls=DOT, zorder=5)
        for w, ls in ((CP, "-"), (CS, DASH), (CR, (0, (6, 1.2, 1, 1.2)))):
            d = (y1 - y0) / w; a.plot([T, T + d], [y1, y0], color=INK, lw=0.7, ls=ls, zorder=4); a.plot([0, d], [y0, y1], color=INK, lw=0.7, ls=ls, zorder=4)
        a.set(xlim=(-20, 1000), ylim=(0, 640), yticks=range(0, 501, 100), xlabel=NUC, ylabel=POS, title=title)
        for q in ((0, 500) if f == "long" else (100, 400)): a.axhline(q, color=RULE, lw=0.5, zorder=1)
        key(a, [("rupture front", c, "-", None, 0), ("first load minimum", c, DOT, None, 0), (f"$C_P$ {1e3 * CP:,.0f} m/s", INK, "-", None, 0), (f"$C_S$ {1e3 * CS:,.0f} m/s", INK, DASH, None, 0), (f"$C_R$ {1e3 * CR:,.0f} m/s", INK, (0, (6, 1.2, 1, 1.2)), None, 0)], loc="upper left", ncol=3)
    cb = fig.colorbar(im, ax=ax, ticks=(0, 0.5, 1), pad=0.01, aspect=25, extend="max"); cb.set_label("Slip rate (m/s)"); cb.outline.set_linewidth(0.5); return fig, ax


def gauge_records():
    fig, ax = panels(2); D, N = pd.read_csv(HERE / "gauges.csv"), pd.read_csv(HERE / "fault_nodes.csv.gz"); grid = np.arange(-200, 1500.0)
    for i, (f, name) in enumerate((("long", "Full fault"), ("short", "Short fault"))):
        a, z = ax[0, i], load(RUN[f]); q = D[(D.fault == f) & (D.sigma_n == 7)]; items = []
        for j, yg in enumerate(z["ev8__yg"]):
            c = RAMP["sim", NAME[f]][j]; a.plot(grid, np.median([np.interp(grid, 1e3 * z[f"ev{n}__t"], lp(z[f"ev{n}__tau"][j] * np.sign(z[f"ev{n}__tau"][j][250]), 20e3)) for n in events(z)], 0), color=c); items.append((f"gauge at {yg:.0f} mm", c, "-", None, 0))
        for x, ls, lab in ((q.front_at_end_us.median(), DASH, "front at the far end"), (q[q.y < 340].arrest.median(), DOT, "slip stops")): a.axvline(x, ymax=0.8, color=MUTED, lw=0.8, ls=ls, zorder=0); items.append((lab, MUTED, ls, None, 0))
        key(a, items, loc="upper right", ncol=3); a.set(xlim=(-100, 1400), ylim=(0.05, 0.56), xlabel=NUC, ylabel="τ 1 mm from the fault / σ$_n$", title=f"{name}, 7 MPa")
        a = ax[1, i]; c = COL["sim", NAME[f]]; m = NAME[f] == "full"; n = N[N.fault == f].groupby("y")[["arrival", "arrest"]].median(); g = D[D.fault == f]; k = n.index < (420 if m else 340)
        a.plot(n.arrival, n.index, color=c); a.plot(n.arrest[k], n.index[k], color=c, ls=DOT, lw=1.4); s = med(g[g.y < 390] if m else g, "y", "dip"); a.errorbar(s[.5], s.index, xerr=[s[.5] - s[.25], s[.75] - s[.5]], ls="none", elinewidth=0.6, **marker("sim", NAME[f], 4)); a.axvline(g.load_min.median(), ymax=0.78, color=INK, lw=0.8, ls=DASH)
        for q in ((0, 500) if m else (100, 400)): a.axhline(q, color=RULE, lw=0.5, zorder=0)
        key(a, [("rupture front", c, "-", None, 0), ("slip stops (95 % of the slip)", c, DOT, None, 0), ("first minimum of τ, gauges", c, None, "o" if m else "s", 0), ("first load minimum", INK, DASH, None, 0)], loc="upper left", ncol=2); a.set(xlim=(0, 1100), ylim=(-10, 640), yticks=range(0, 501, 100), xlabel=NUC, ylabel=POS, title=f"{name}, 2–8 MPa")
    return fig, ax


def slip_weakening():
    D = pd.read_csv(HERE / "first_dip.csv"); D = D[D.sigma_n >= 6].assign(slip_n=lambda d: d.slip_um / d.sigma_n, rate_n=lambda d: d.slip_rate / d.sigma_n); fig, ax = panels(2); a = ax[0, 0]
    for f, r in RUN.items():
        z = load(r); C = []; s = np.arange(11, 130.0)
        for n in events(z):
            y, sl, sn, arr, t = (z[f"ev{n}__{k}"] for k in ("y", "slip", "sn_local", "arr", "t")); j = np.abs(y - 250).argmin(); k0 = np.searchsorted(t, arr[j] - .03); x = np.convolve(sn[:, j], np.ones(15) / 15, "same"); u = np.maximum.accumulate(sl[:, j] - sl[k0, j]); e = np.argmax(u); C.append(np.interp(s, u[k0:e], x[k0:e]))
        c = np.median(C, 0); c = 100 * (c / c[2] - 1); a.plot(s, c, color=COL["sim", NAME[f]]); m = D[(D.run == r) & D.y.between(247, 253)].slip_um.median(); v = np.interp(m, s, c); a.plot(m, v, ls="none", zorder=5, **marker("sim", NAME[f], 4.5)); q = f == "short"; a.annotate(f"{m:.0f} µm", (m, v), xytext=(-5 if q else 5, -3), textcoords="offset points", ha="right" if q else "left", va="top", fontsize=6)
    a.axhline(0, color=RULE, lw=0.5, zorder=0); key(a, [FULL, SHORT], loc="upper right"); a.set(xlim=(10, 130), ylim=(-9, 4), xlabel="Slip on the fault (µm)", ylabel="Change of τ on the fault after D$_c$ (%)", title="Position 250 mm, 7 MPa")
    a, b = ax[0, 1], ax[1, 0]
    for f in ("long", "short"):
        q = D[D.fault == f]; q = q.assign(p=q.y // 12.5 * 12.5 + 6.25); g = q.groupby("p")[["dip_us", "front_us"]].median(); ok = lambda d: d[(d.index > (125 if f == "long" else 190)) & (d.index < 290)]; w = ok(g); a.plot(g.index, g.front_us, color=COL["sim", NAME[f]]); a.plot(w.index, w.dip_us, ls="none", **marker("sim", NAME[f]))
        x, v0, v1 = 231.25, g.front_us[231.25], g.dip_us[231.25]; m = 3 if f == "long" else -3; a.annotate("", (x + m, v1 - 3), (x + m, v0), arrowprops=dict(arrowstyle="<->", lw=0.7, color=COL["sim", NAME[f]], shrinkA=0, shrinkB=0, mutation_scale=6), zorder=6)
        a.text(x + 2 * m, v0 + (0.4 if f == "long" else 0.3) * (v1 - v0), f"{v1 - v0:.0f} µs", fontsize=6, color=COL["sim", NAME[f]], ha="left" if f == "long" else "right", va="center"); bars(b, ok(med(q, "p", "slip_n")), lw=0.8, **marker("sim", NAME[f]))
    key(a, [("full fault: first dip of τ", F, None, "o", 0), ("short fault: first dip of τ", S, None, "s", 0), ("full fault: rupture front", F, "-", None, 0), ("short fault: rupture front", S, "-", None, 0)], loc="upper left", ncol=2); a.set(xlim=(100, 325), ylim=(0, 300), xlabel=POS, ylabel=NUC, title="6–8 MPa")
    key(b, [FULL, SHORT], loc="upper right"); b.set(xlim=(100, 325), ylim=(0, 14), xlabel=POS, ylabel="Slip at the first dip / σ$_n$ (µm/MPa)", title="6–8 MPa")
    a = ax[1, 1]; a.axhline(1, color=INK, lw=0.6); cols = ["local_sn", "rate_n", "lag_us", "slip_n"]
    for by, lo, hi, dx, fill in (("y", 200, 290, -0.13, INK), ("distance", 125, 190, 0.13, "white")):
        q = D[D[by].between(lo, hi)]; b = q.groupby(["fault", "sigma_n", q[by] // 12.5])[cols].median(); R = (b.xs("short", level="fault") / b.xs("long", level="fault")).quantile([0, .5, 1]); print(by, R.round(2).to_dict())
        for x, (v0, m, v1) in enumerate(R.T.values): a.errorbar(x + dx, m, yerr=[[m - v0], [v1 - m]], marker="D", ms=4, color=INK, mfc=fill, mew=0.8, elinewidth=0.8); a.text(x + dx + (-0.08 if dx < 0 else 0.08), m + (0.05 if 0.97 < m < 1.03 else 0), f"{m:.2f}", fontsize=6, va="center", ha="right" if dx < 0 else "left")
    key(a, [("same position, 200–290 mm", INK, None, "D", 1), ("same distance from the loading end, 125–190 mm", INK, None, "D", 0)], loc="upper left"); a.set(xlim=(-0.5, 3.5), ylim=(0.4, 2.4), xticks=range(4), ylabel="Short fault / full fault", title="6–8 MPa; median, and range over position and σ$_n$"); a.set_xticklabels(("local normal\nstress", "slip rate", "time from front\nto dip", "slip at\nthe dip")); a.tick_params(axis="x", length=0); return fig, ax


def wave_and_swing():
    Z = np.load(HERE / "wave_and_swing.npz"); D = pd.read_csv(HERE / "first_dip.csv"); D = D[D.sigma_n >= 6]; Gz = pd.read_csv(HERE / "gauges.csv"); fig, ax = panels(2); OFF, W = 14, 145.0; sat = "#8c8c88"
    cmap = LinearSegmentedColormap.from_list("rot", ("#6b4a1f", "#c9a66b", "#ffffff", "#8c8c88", "#2f2f2d")); a = ax[0, 0]; tb = float(Z["curl_t_b"]); a.pcolormesh(Z["gy"], Z["gx"], Z["curl_b"].T, cmap=cmap, vmin=-0.8, vmax=0.8, shading="nearest", rasterized=True)
    a.plot([0, 550], [200, 200], color=F, lw=0.9); r = CS * (tb + OFF); y = np.linspace(0, 330, 200); x = 200 + 2 * W - np.sqrt(np.maximum(r ** 2 - y ** 2, 0)); k = (x < 345) & (x > 0); a.plot(y[k], x[k], color=INK, lw=0.9, ls=DASH)
    q = D[(D.fault == "long") & D.y.between(150, 285)]; m = q.groupby("y").dip_us.median(); yd = np.interp(tb, m.values, m.index); a.plot(yd, 200, ls="none", zorder=5, **marker("sim", "full", 4.5)); print(f"snapshot {tb:.0f} us, dip at y {yd:.0f} mm, predicted front at {np.sqrt(r ** 2 - (2 * W) ** 2):.0f} mm"); a.axhline(345, color=RULE, lw=0.5)
    key(a, [("predicted S wave, reflected at the far side", INK, DASH, None, 0), ("fault", F, "-", None, 0), ("first dip of τ at this time", F, None, "o", 0)], loc="upper left", ncol=2); a.text(545, 330, "stationary block", fontsize=6, color=MUTED, ha="right", va="top"); a.text(490, 10, "moving block", fontsize=6, color=MUTED, ha="right"); a.set(xlim=(0, 550), ylim=(0, 440), yticks=(0, 100, 200, 300), xlabel=POS, ylabel="Position across the blocks (mm)", title=f"Rotation (S waves), full fault, 8 MPa, {tb:.0f} µs")
    a = ax[0, 1]; t, S_, x = Z["section_t_full"], Z["section_full"], Z["x"]; tg = np.arange(70, 320, 3.0); V = np.array([np.interp(tg, t, S_[:, k]) for k in range(len(x))]); a.pcolormesh(tg, x - 200, 100 * V, cmap=cmap, vmin=-6, vmax=6, shading="nearest", rasterized=True); a.axhline(0, color=F, lw=0.9); d = float(np.interp(200, m.index, m.values)); sx = np.sqrt(1 / CS ** 2 - 1 / 3.05 ** 2); s = np.array([-150, 130.0]); a.plot(d - s * sx, s, color=INK, lw=0.9, ls=DASH); a.plot(d, 0, ls="none", zorder=5, **marker("sim", "full", 4.5))
    a.text(315, 140, "stationary block", fontsize=6, color=MUTED, ha="right", va="top"); a.text(315, -195, "moving block", fontsize=6, color=MUTED, ha="right"); key(a, [("S wave, 1,668 m/s", INK, DASH, None, 0), ("fault", F, "-", None, 0), ("first dip of τ", F, None, "o", 0), ("less normal stress", sat, "-", None, 0), ("more normal stress", "#c9a66b", "-", None, 0)], loc="upper left", ncol=3); a.set(xlim=(70, 320), ylim=(-200, 245), yticks=(-200, -100, 0, 100), xlabel=NUC, ylabel="Distance from the fault (mm)", title="Change of normal stress at 200 mm, full fault, 6–8 MPa")
    a, b = ax[1, 0], ax[1, 1]; a.axhline(0, color=RULE, lw=0.5, zorder=0); c = np.arange(-50, 1090, 15.0)
    for f in ("long", "short"):
        B_, col = Z[f"block_{NAME[f]}"], COL["sim", NAME[f]]; v = np.array([B_[np.abs(B_[:, 0] - u) < 20, 1].mean() for u in c]); a.plot(c, v, color=col); i = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0) & (c[:-1] > 500))[0]; t0 = c[i] + 15 * v[i] / (v[i] - v[i + 1]); stop = Gz[(Gz.fault == f) & (Gz.y < 340)].arrest.median(); print(f, "block stops", round(t0), "slip stops", round(stop))
        z = load(RUN[f]); grid = np.arange(-50, 1090.0); T = np.median([np.mean([np.interp(grid, 1e3 * z[f"ev{n}__t"], lp(w * np.sign(w[250]), 20e3)) for w in z[f"ev{n}__tau"]], 0) for n in events(z)], 0); b.plot(grid, T, color=col); k = np.argmin(np.where(grid > 500, T, 9)); b.plot(grid[k], T[k], ls="none", zorder=5, **marker("sim", NAME[f], 4.5)); print("  lowest gauge mean", grid[k])
        for g in (a, b): g.axvline(stop, ymax=0.72, color=col, lw=0.8, ls=DOT, zorder=0); g.axvline(t0, ymax=0.72, color=col, lw=0.8, ls=DASH, zorder=0)
    own = lambda n, m1: [(f"full fault{n}", F, "-", m1 and "o", 0), (f"short fault{n}", S, "-", m1 and "s", 0), ("slip stops", INK, DOT, None, 0), ("block stops", INK, DASH, None, 0)]
    key(a, own("", None), loc="upper left", ncol=2); a.set(xlim=(-50, 1080), ylim=(-25, 85), xlabel=NUC, ylabel="Mean velocity of the block / σ$_n$ (mm/s/MPa)", title="Moving block, 6–8 MPa"); key(b, own(", lowest marked", 1), loc="upper right", ncol=2); b.set(xlim=(-50, 1080), ylim=(0.1, 0.42), xlabel=NUC, ylabel="τ 1 mm from the fault / σ$_n$", title="Mean of the gauges, 7 MPa"); return fig, ax


def overshoot_timing():
    M = pd.read_csv(HERE / "model_minimum.csv"); L = M[M.y < 0]; D = pd.read_csv(HERE / "gauges.csv"); fig, ax = panels(2); a = ax[0, 0]; t = np.arange(-0.25, 3, .002)
    for f in ("long", "short"):
        z = load(RUN[f]); q = L[L.run == RUN[f]]; y = np.median([np.interp(t, z[f"ev{n}__t"], z[f"ev{n}__load"]) for n in events(z)], 0); c = COL["sim", NAME[f]]; m, T = 1e3 * q.load_min_ms.median(), 1e3 * q.rupture_ms.median(); a.plot(1e3 * t, y, color=c); a.plot(m, np.interp(m / 1e3, t, y), ls="none", zorder=5, **marker("sim", NAME[f], 4.5)); a.axvline(T, ymax=0.78, color=c, lw=0.8, ls=DASH, zorder=0)
    key(a, [("full fault: load", F, "-", None, 0), ("full fault: front at the far end", F, DASH, None, 0), ("full fault: first minimum", F, None, "o", 0), ("short fault: load", S, "-", None, 0), ("short fault: front at the far end", S, DASH, None, 0), ("short fault: first minimum", S, None, "s", 0)], loc="upper right", ncol=2); a.set(xlim=(-250, 2500), ylim=(0.16, 0.44), xlabel=NUC, ylabel="Load / normal stress", title="7 MPa")
    a, b = ax[0, 1], ax[1, 0]
    for f in ("long", "short"):
        q = L[L.fault == f]; k = marker("sim", NAME[f], 3); a.plot(1e3 * q.rupture_ms, 1e3 * q.load_min_ms, ls="none", zorder=3, **k); s = 1e3 * q.groupby("sigma_n").period_ms.median(); b.plot(s.index, s, lw=0.8, **k)
        if f == "long": p = np.polyfit(q.rupture_ms, q.load_min_ms, 1); x = np.array([180, 340.0]); a.plot(x, 1e3 * np.polyval(p, x / 1e3), color=F, lw=0.7, ls=DASH, zorder=1)
    key(a, [("full fault", F, None, "o", 0), ("short fault", S, None, "s", 0), ("line through the full fault, extended", F, DASH, None, 0)], loc="upper left"); a.set(xlim=(170, 350), ylim=(740, 920), xlabel="Rupture duration (µs)", ylabel="First load minimum (µs)", title="2–8 MPa, every event")
    key(b, [FULL, SHORT], loc="upper left"); b.set(xlim=(1.5, 8.5), ylim=(840, 1000), xticks=(2, 4, 6, 8), xlabel=SIG, ylabel="Period of the load swing (µs)", title="Load swing after the event"); a = ax[1, 1]; W = (("front_at_end_us", DASH, "front at the far end"), ("arrest", DOT, "slip stops"), ("load_min", "-", "first load minimum"))
    for f in ("long", "short"):
        q = D[D.fault == f]; q = q.assign(arrest=q.arrest.where(q.y < 340)).groupby("sigma_n")[[w[0] for w in W]].median()
        for col, ls, _ in W: a.plot(q.index, q[col], ls=ls, lw=0.9, **marker("sim", NAME[f], 3))
    key(a, [("full fault", F, None, "o", 0), ("short fault", S, None, "s", 0)] + [(n, INK, ls, None, 0) for _, ls, n in W], loc="upper left", ncol=2); a.set(xlim=(1.5, 8.5), ylim=(0, 1250), xticks=(2, 4, 6, 8), xlabel=SIG, ylabel=NUC, title="Stages of an event"); return fig, ax


def overshoot_experiment():
    M = pd.read_csv(HERE / "model_minimum.csv"); L, Y = M[M.y < 0], M[M.y > 0]; E = pd.read_csv(HERE / "experiment_minimum.csv"); W, X = np.load(HERE / "waveforms.npz"), np.load(HERE / "experiment_waveforms.npz"); t = W["t"]; ev = E.groupby(["test", "sigma_n", "event"])[["rupture_ms", "minimum_ms", "period_ms"]].median().reset_index(); fig, ax = panels(2); a = ax[0, 0]
    a.axhline(0, color=RULE, lw=0.5, zorder=0); P = {f: L[L.fault == f].period_ms.median() for f in ("long", "short")}; pe = ev[ev.test == "T0242"].period_ms.iloc[0]; a.plot(t / P["long"], W["TS0476"], color=F); a.plot(t / P["short"], W["TS0482"], color=S); a.plot(t / pe, X["T0242"], color=COL["exp", "full"], lw=1.2)
    key(a, [(f"experiment T0242, full fault (period {pe:.1f} ms)", COL["exp", "full"], "-", None, 0), (f"simulation, full fault (period {P['long']:.2f} ms)", F, "-", None, 0), (f"simulation, short fault (period {P['short']:.2f} ms)", S, "-", None, 0)], loc="upper right"); a.set(xlim=(-0.05, 2.1), ylim=(-0.45, 1.6), xlabel="Time from nucleation / swing period", ylabel="(τ − final) / (before − final)", title="Near mid-fault, 7 MPa")
    a = ax[0, 1]; SIM = [("simulation, full fault", F, "-", "o", 0), ("simulation, short fault", S, "-", "s", 0)]
    for f in ("long", "short"): s = (L.load_min_ms / L.period_ms)[L.fault == f].groupby(L.sigma_n).median(); a.plot(s.index, s, lw=0.8, **marker("sim", NAME[f]))
    for e, sn, m, c in TESTS: v = (ev.minimum_ms / ev.period_ms)[ev.test == e].quantile([.25, .5, .75]).values; a.errorbar(sn, v[1], yerr=[[v[1] - v[0]], [v[2] - v[1]]], marker=m, ms=4, color=c, elinewidth=0.6)
    key(a, KEYT + SIM, loc="upper left", ncol=2); a.set(xlim=(1.5, 8.5), ylim=(0.6, 1.3), xticks=(2, 4, 6, 8), xlabel=SIG, ylabel="Time of the minimum / swing period", title="Time of the overshoot"); a = ax[1, 0]
    for e, sn, m, c in TESTS: bars(a, med(E[E.test == e], "y", "ratio"), marker=m, ms=3.5, lw=0.8, color=c)
    for f in ("long", "short"): bars(a, med(Y[Y.fault == f], "y", "ratio"), lw=0.8, **marker("sim", NAME[f]))
    key(a, [(n, c, "-", m, 1) for n, c, _, m, _ in KEYT] + SIM, loc="upper left", ncol=2); a.set(xlim=(80, 420), ylim=(0, 0.6), xlabel=POS, ylabel="Overshoot / stress drop", title="Depth of the overshoot; simulation 2–8 MPa"); a = ax[1, 1]
    for e, sn, m, c in TESTS: q = ev[ev.test == e]; a.plot(1e3 * q.rupture_ms, q.minimum_ms, m, ms=3, color=c, mec="white", mew=0.25)
    q = ev[ev.test == "T0244"]; p = np.polyfit(q.rupture_ms, q.minimum_ms, 1); x = np.array([310, 750.0]); a.plot(x, np.polyval(p, x / 1e3), color=INK, lw=0.8); key(a, KEYT + [(f"line through T0244, slope {p[0]:.1f}", INK, "-", None, 0)], loc="upper left"); a.set(xlim=(170, 800), ylim=(3.5, 5), xlabel="Rupture duration (µs)", ylabel="Time of the minimum (ms)", title="Experiment, full fault, every event"); return fig, ax


def experiment_lowest_tau():
    E = pd.concat([pd.read_csv(EXP / f"{e}/analysis/local_slip_{e}_run3.csv").merge(pd.read_csv(EXP / f"{e}/analysis/overshoot_{e}_run3.csv").drop_duplicates("event")[["event", "front_at_load_end_ms"]], on="event").assign(test=e, sigma_n=sn) for e, sn, _, _ in TESTS])
    E = E.assign(T=1e3 * (E.front_at_leading_edge_ms - E.front_at_load_end_ms), low=1e3 * (E.tau_min_ms - E.front_at_load_end_ms)); E["back"] = E["T"] + (500 - E.x_mm) / 1.4; fig, ax = panels(2); a = ax[0, 0]; rel = np.arange(-60, 1200.0); z = np.load(HERE.parent / "damping_comparison/experiment_traces.npz"); te = 1e3 * z["t"]; x = z["T0242"]
    a.plot(te, np.nanmedian(x - np.nanmean(x[:, (te > -600) & (te < -100)], 1, keepdims=True), 0), color=COL["exp", "full"], lw=1.2)
    for f, gauges in (("long", (250.0,)), ("short", (230.0, 270.0))):
        z = load(RUN[f]); C = []
        for n in events(z):
            t, y, arr, yg = 1e3 * z[f"ev{n}__t"], z[f"ev{n}__y"], 1e3 * z[f"ev{n}__arr"], list(z[f"ev{n}__yg"]); ok = np.isfinite(arr)
            for g in gauges: i = yg.index(g); v = z[f"ev{n}__tau"][i]; v = lp(v * np.sign(v[250]), 20e3); C.append(np.interp(rel + np.interp(g, y[ok], arr[ok]), t, v) - v[(t > -250) & (t < -50)].mean())
        a.plot(rel, np.median(C, 0), color=COL["sim", NAME[f]])
    key(a, [("experiment T0242, full fault, 250 mm", COL["exp", "full"], "-", None, 0), ("simulation, full fault, 250 mm", F, "-", None, 0), ("simulation, short fault, 230 and 270 mm", S, "-", None, 0)], loc="upper right"); a.set(xlim=(-60, 1200), ylim=(-0.22, 0.16), xlabel="Time from the front at the gauge (µs)", ylabel="Change of τ / σ$_n$", title="7 MPa")
    place = [(f"experiment, gauge at {x} mm", c, None, "o", 1) for x, c in ((250, B[1]), (325, B[2]))]; a = ax[0, 1]
    for (_, q), c in zip(E.groupby("x_mm"), B[1:]): s = med(q, "sigma_n", "slip_at_tau_min_um"); bars(a, s, ls="none", marker="o", ms=3.5, color=c); a.plot([0, 8.5], [0, 8.5 * (s[.5] * s.index).sum() / (s.index.values ** 2).sum()], color=c, lw=0.7)
    key(a, place + [("proportional to σ$_n$", MUTED, "-", None, 0)], loc="upper left"); a.set(xlim=(0, 9), ylim=(0, 85), xlabel=SIG, ylabel="Slip at the lowest τ (µm)", title="Experiment, full fault"); lines = [(n.replace("experiment, ", ""), c, "-", None, 0) for n, c, *_ in place]
    for a, col, lab, title in ((ax[1, 0], "T", "Rupture duration (µs)", "Experiment: against the rupture duration"), (ax[1, 1], "back", "S wave back from the far end (µs)", "Experiment: against the returning S wave (1,400 m/s)")):
        for (x, e), q in E.groupby(["x_mm", "test"]): u, v = q[col].quantile([.25, .5, .75]).values, q.low.quantile([.25, .5, .75]).values; a.errorbar(u[1], v[1], xerr=[[u[1] - u[0]], [u[2] - u[1]]], yerr=[[v[1] - v[0]], [v[2] - v[1]]], marker=next(m for n, _, m, _ in TESTS if n == e), ms=4, color=B[1] if x == 250 else B[2], elinewidth=0.6)
        extra = [("same time", INK, DASH, None, 0)] if col == "back" else [("1.7 × rupture duration", INK, DASH, None, 0)]; x = np.array([150, 900.0]); a.plot(x, x * (1 if col == "back" else 1.7), color=INK, lw=0.7, ls=DASH, zorder=0); key(a, [(f"{e}, {sn} MPa", INK, None, m, 1) for e, sn, m, _ in TESTS] + lines + extra, loc="upper left", ncol=2); a.set(xlim=(200, 600) if col == "T" else (300, 800), ylim=(250, 1350), xlabel=lab, ylabel="Time of the lowest τ (µs)", title=title)
    return fig, ax


if __name__ == "__main__":
    for make in (slip_rate_xt, gauge_records, slip_weakening, wave_and_swing, overshoot_timing, overshoot_experiment, experiment_lowest_tau):
        if len(sys.argv) == 2 or make.__name__ in sys.argv[2:]:
            fig, ax = make(); letters(ax.flat, dx=-0.12); save(fig, HERE / make.__name__); print(make.__name__)
