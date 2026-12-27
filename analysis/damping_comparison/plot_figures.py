"""All figures of this folder except gauge_jitter, from its tables only (no simulation output needed). Usage: plot_figures.py [figure ...]
Two columns, panels of one size, colours of ../figstyle.py: green = simulation, full fault; orange = simulation, short fault;
blue = experiment. Damping = shade and marker: light circle none, middle diamond solid, dark triangle solid + boundary."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from figstyle import COL, RAMP, INK, MUTED, RULE, panels, key, letters, save  # noqa: E402
from runs import DAMPINGS  # noqa: E402
S, X, E, V = (pd.read_csv(HERE / f"{n}.csv") for n in ("summary_model", "summary_experiment", "events_all_runs", "local_speed_along_fault"))
NAME = {"long": "full", "short": "short"}; SHADE, MARK = dict(zip(DAMPINGS, (3, 2, 0))), dict(zip(DAMPINGS, "oD^")); DASH, DOT = (0, (3.5, 1.3)), (0, (1, 1.2)); CS, CR = 1667.6, 1519.0
LABEL = {"none": "no damping", "solid": "solid damping", "solid + boundary": "solid + boundary damping"}; SIG = "Normal stress on the fault (MPa)"; BLUE = COL["exp", "full"]
shade = lambda f, d: RAMP["sim", NAME[f]][SHADE[d]]
PANELS = (("Cf_m_s", "Rupture speed (m/s)", 1, (700, 2600)), ("slip_mean_um", "Mean slip of an event (µm)", 1, (0, 560)), ("mu_k", "Lowest load friction after the event", 1, (0, 0.45)),
          ("overshoot_gauges", "Overshoot ratio, gauges", 1, (0, 0.75)), ("overshoot_load", "Overshoot ratio, load record", 1, (0, 0.5)), ("ring_low_early", "Ringing 1.5\u20135 kHz, rms τ / σ$_n$ (%)", 100, (0.02, 20)))


def six(draw, items, exp):
    fig, ax = panels(3)
    for a, (k, label, scale, lim) in zip(ax.flat, PANELS):
        draw(a, k, scale); x = X[X.quantity == k]; own = list(items)
        if exp and len(x):
            a.errorbar(x.sigma_n, scale * x["median"], yerr=scale * np.vstack([x["median"] - x.q25, x.q75 - x["median"]]), color=BLUE, marker="o", ms=4, ls="none", elinewidth=0.7, zorder=4); own.append(("experiment, full fault", BLUE, None, "o", 1))
        if k == "Cf_m_s":
            for v, ls, l in ((CR, DOT, "$C_R$"), (CS, DASH, "$C_S$")): a.axhline(v, color=MUTED, lw=0.7, ls=ls, zorder=1); own.append((l, MUTED, ls, None, 0))
        a.set(xlim=(1.5, 8.5), ylim=lim, xticks=range(2, 9), xlabel=SIG, ylabel=label)
        if k.startswith("ring"): a.set_yscale("log"); a.set_yticks((0.1, 1, 10), ("0.1", "1", "10"))
        key(a, own, loc="upper left", ncol=2)
    return fig, ax


def curve(a, f, d, k, scale):
    s = S[(S.fault == f) & (S.damping == d) & (S.mesh_mm == 1)].sort_values("sigma_n"); a.plot(s.sigma_n, scale * s[k], color=shade(f, d), marker=MARK[d], ms=3.5, mfc="white", mew=0.8, lw=0.9, zorder=3)


def by_damping(f, exp): return six(lambda a, k, c: [curve(a, f, d, k, c) for d in DAMPINGS], [(LABEL[d], shade(f, d), "-", MARK[d], 0) for d in DAMPINGS], exp)
def damping_long_fault(): return by_damping("long", True)
def damping_short_fault(): return by_damping("short", False)


def short_vs_long_fault():
    two = [(f, d) for d in ("none", "solid + boundary") for f in ("long", "short")]; return six(lambda a, k, c: [curve(a, f, d, k, c) for f, d in two], [(f"{NAME[f]}, {LABEL[d].replace(' damping', '') if d != 'none' else LABEL[d]}", shade(f, d), "-", MARK[d], 0) for f, d in two], False)


def local_speed_along_fault():
    fig, ax = panels(2)
    for i, d in enumerate(("none", "solid + boundary")):
        for j, f in enumerate(("long", "short")):
            a = ax[i, j]; items = []
            for s, k in ((2.0, 3), (4.0, 2), (6.0, 1), (8.0, 0)): q = V[(V.fault == f) & (V.damping == d) & (V.sigma_n == s)]; c = RAMP["sim", NAME[f]][k]; a.plot(q.y_mm, q.speed_m_s, color=c); items.append((f"{s:g} MPa", c, "-", None, 0))
            for v, ls, l in ((CR, DOT, "$C_R$"), (CS, DASH, "$C_S$")): a.axhline(v, color=MUTED, lw=0.7, ls=ls, zorder=1); items.append((l, MUTED, ls, None, 0))
            key(a, items, loc="upper right", ncol=3); a.set(xlim=(0, 500), ylim=(600, 3400), xlabel="Position along the fault (mm)", ylabel="Local rupture speed (m/s)", title=f"{NAME[f].capitalize()} fault, {LABEL[d]}")
    return fig, ax


def records_7MPa():
    Z, XT = np.load(HERE / "model_traces.npz"), np.load(HERE / "experiment_traces.npz"); t = Z["t"]; fig, ax = panels(2); name = lambda f, d: S[(S.fault == f) & (S.damping == d) & (S.sigma_n == 7) & (S.mesh_mm == 1)].run.iloc[0]
    for j, f in enumerate(("long", "short")):
        items = [(LABEL[d], shade(f, d), "-", None, 0) for d in DAMPINGS]
        for i, (what, lab, lim) in enumerate((("load", "Load / normal stress", (0.05, 0.5)), ("gauge", "τ near mid-fault / normal stress", (0, 0.5)))):
            a = ax[i, j]
            for d in DAMPINGS: a.plot(t, Z[f"{name(f, d)}_{what}"], color=shade(f, d), lw=0.8)
            own = list(items)
            if i and f == "long": e = XT["T0242"]; a.plot(XT["t"], np.nanmedian(e - np.nanmean(e[:, XT["t"] < -0.1], 1, keepdims=True), 0) + np.nanmean(Z[f"{name('long', 'none')}_gauge"][t < -0.1]), color=BLUE, lw=1, zorder=5); own.append(("experiment T0242, level before the event shifted to the model", BLUE, "-", None, 0))
            key(a, own, loc="upper right"); a.set(xlim=(t[0], t[-1]), ylim=lim, xlabel="Time after the front (ms)", ylabel=lab, title=f"{NAME[f].capitalize()} fault, 7 MPa, last event")
    return fig, ax


def mesh_1_vs_0p5mm():
    fig, ax = panels(2)
    for a, (k, lab, lim) in zip(ax.flat, (("Cf_m_s", "Rupture speed (m/s)", (1300, 1650)), ("slip_mean_um", "Mean slip of an event (µm)", (0, 700)), ("overshoot_gauges", "Overshoot ratio, gauges", (0, 0.8)), ("mu_k", "Lowest load friction after the event", (0, 0.35)))):
        items = []
        for h, ls, m in ((1.0, "-", "o"), (0.5, DASH, "D")):
            for s, i in ((2.0, 3), (6.0, 2), (8.0, 0)): c = RAMP["sim", "full"][i]; q = E[(E.fault == "long") & (E.damping == "none") & (E.sigma_n == s) & (E.mesh_mm == h)]; a.plot(q.event, q[k], color=c, marker=m, ms=3.5, mfc="white", mew=0.8, lw=0.8, ls=ls); items.append((f"{s:g} MPa, {h:g} mm mesh", c, ls, m, 0))
        key(a, items, loc="upper right", ncol=2); a.set(xticks=range(2, 9), ylim=lim, xlabel="Event", ylabel=lab, title="Full fault, no damping")
    return fig, ax


def damping_and_rupture():
    D, L, Z = pd.read_csv(HERE / "damping_and_rupture.csv"), pd.read_csv(HERE / "late_slip.csv"), np.load(HERE / "late_slip_7MPa.npz"); D = D[D.event >= 3]; fig, ax = panels(2); six_ = [(f"{NAME[f]}, {LABEL[d]}", shade(f, d), "-", MARK[d], 0) for f in ("long", "short") for d in DAMPINGS]
    for a, T, col, k in ((ax[0, 0], D, "speed", 1 / CS), (ax[1, 0], L, "late", 100)):
        for f in ("long", "short"):
            for d in DAMPINGS: s = k * T[(T.fault == f) & (T.damping == d)].groupby("sigma_n")[col].median(); a.plot(s.index, s, color=shade(f, d), marker=MARK[d], ms=3.5, mfc="white", mew=0.8, lw=0.9)
    a = ax[0, 0]; a.axhline(1, color=MUTED, lw=0.7, ls=DASH, zorder=1); key(a, six_ + [("$C_S$", MUTED, DASH, None, 0)], loc="upper left"); a.set(xlim=(1.5, 8.5), ylim=(0.6, 1.9), xticks=range(2, 9), xlabel=SIG, ylabel="Rupture speed at mid-fault / $C_S$", title="Rupture speed")
    a = ax[0, 1]
    for f in ("long", "short"):
        for d in ("none", "solid + boundary"): a.plot(Z["t"], Z[f"{f}_{d}"], color=shade(f, d))
    key(a, [(f"{NAME[f]}, {LABEL[d]}", shade(f, d), "-", None, 0) for f in ("long", "short") for d in ("none", "solid + boundary")], loc="lower right"); a.set(xlim=(-0.25, 9.9), ylim=(0, 56), xlabel="Time from nucleation (ms)", ylabel="Mean slip / σ$_n$ (µm/MPa)", title="Slip of one event, 7 MPa")
    a = ax[1, 0]; key(a, six_, loc="upper left", ncol=2); a.set(xlim=(1.5, 8.5), ylim=(-0.5, 16), xticks=range(2, 9), xlabel=SIG, ylabel="Slip after 1.25 ms (% of the event)", title="Slip while the block rings")
    a = ax[1, 1]; a.axhline(1, color=INK, lw=0.6); cols = ("speed", "duration_us", "load_before", "load_after", "slip_um"); M = D.merge(L[["run", "event", "slip_um"]], on=["run", "event"]).groupby(["fault", "sigma_n", "damping"])[list(cols)].median().unstack()
    for f, dx, m in (("long", -0.12, "o"), ("short", 0.12, "s")):
        for x, c in enumerate(cols): v = (M.loc[f][c]["solid + boundary"] / M.loc[f][c]["none"]).quantile([0, .5, 1]).values; a.errorbar(x + dx, v[1], yerr=[[v[1] - v[0]], [v[2] - v[1]]], marker=m, ms=4, color=COL["sim", NAME[f]], mfc="white", mew=0.8, elinewidth=0.8); print(f, c, v.round(2))
    key(a, [("full fault: median, range over 2–8 MPa", COL["sim", "full"], "-", "o", 0), ("short fault: median, range over 2–8 MPa", COL["sim", "short"], "-", "s", 0)], loc="upper left"); a.set(xlim=(-0.5, 4.5), ylim=(0.6, 2), xticks=range(5), ylabel="Solid + boundary / no damping", title="Effect of the damping"); a.set_xticklabels(("rupture\nspeed", "rupture\nduration", "load\nbefore", "load\nafter", "slip")); a.tick_params(axis="x", length=0)
    return fig, ax


if __name__ == "__main__":
    for make in (damping_long_fault, damping_short_fault, short_vs_long_fault, local_speed_along_fault, records_7MPa, mesh_1_vs_0p5mm, damping_and_rupture):
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]: fig, ax = make(); letters(ax.flat, dx=-0.12); save(fig, HERE / make.__name__); print(make.__name__)
