"""Figure of the boundary-damping scan (scan.csv, traces.npz)."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; d = pd.read_csv(HERE / "scan.csv"); z = np.load(HERE / "traces.npz"); t = z["t"]
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "mathtext.default": "regular", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42, "savefig.dpi": 300})
C = dict(zip(d.boundary, ("#b5b5b2", "#84b9f3", "#f47230", "#257de0", "#0e3d7e"))); fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.4), constrained_layout=True)
for a, key, title, yl in ((ax[0, 0], "load", "Load record", "Load / normal stress"), (ax[0, 1], "g400", "Gauge at 400 mm", "Shear stress / normal stress")):
    for c in d.boundary:
        a.plot(t, z[f"c{c:g}_{key}"], color=C[c], lw=1.6 if c == 0.25 else 0.9, zorder=3 if c == 0.25 else 2, label=f"{c:g}")
    a.set(xlim=(-0.5, 10), xlabel="Time from the nucleation (ms)", ylabel=yl, title=title)
for y, l in ((0.458, "T0242 before"), (0.266, "T0242 after")):
    ax[0, 0].axhline(y, color="#191919", lw=0.8, ls=(0, (4, 3)), zorder=1); ax[0, 0].text(3.0 if y < 0.4 else 9.9, y + (-0.035 if y < 0.4 else 0.004), l, fontsize=6.5, ha="left" if y < 0.4 else "right", color="#666666")
ax[0, 0].legend(title="boundary damping (x ρc$_p$)", ncol=3, title_fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.9))
a = ax[1, 0]; k = d.boundary > 0; a.plot(d.boundary, d.zeta, "o-", color="#257de0", ms=5); a.axhspan(0.18, 0.23, color="#e9e9e6", lw=0); a.text(0.02, 0.205, "experiments, slow swing (rough)", fontsize=6.5, va="center", color="#666666")
a.axhline(0.0255, color="#191919", lw=0.8, ls=(0, (4, 3))); a.text(1.0, 0.029, "needed at 2 MPa", fontsize=6.5, ha="right", color="#666666"); a.set(xlabel="Boundary damping (x ρc$_p$)", ylabel="Damping ratio of the load swing", ylim=(0, 0.25), title="Decay of the swing")
a = ax[1, 1]
for col, l, c, m in (("first_min_after_end_ms", "time of the first load minimum", "#257de0", "o"), ("slip_um", "slip", "#f47230", "s"), ("settled", "settled load level", "#00b894", "D")):
    a.plot(d.boundary, d[col] / d[col].iloc[-1], m + "-", color=c, ms=5, label=l)
a.axvline(0.25, color="#666666", lw=0.8, ls=(0, (4, 3))); a.text(0.265, 1.22, "chosen", fontsize=6.5, color="#666666"); a.set(xlabel="Boundary damping (x ρc$_p$)", ylabel="Value / value at 1", ylim=(0.8, 1.25), title="Effect on the event"); a.legend(loc="lower right")
for a, c in zip(ax.flat, "abcd"): a.text(-0.15, 1.04, c, transform=a.transAxes, fontsize=9, fontweight="bold")
fig.savefig(HERE / "damping_floor.png"); fig.savefig(HERE / "damping_floor.pdf")
