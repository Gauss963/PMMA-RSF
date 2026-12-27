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


if __name__ == "__main__":
    for make in (damping_long_fault, damping_short_fault, short_vs_long_fault, local_speed_along_fault, records_7MPa, mesh_1_vs_0p5mm):
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]: fig, ax = make(); letters(ax.flat, dx=-0.12); save(fig, HERE / make.__name__); print(make.__name__)
