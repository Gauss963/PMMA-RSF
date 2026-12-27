"""How the LSW model becomes supershear, and which mu_s, mu_k give the load ratios of the experiment. Needs collect.py's files."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; S, L = pd.read_csv(HERE / "speeds.csv"), pd.read_csv(HERE / "load_ratios.csv"); F = np.load(HERE / "fronts.npz")
sys.path.insert(0, str(HERE.parent))
from figstyle import RAMP, INK, MUTED, RULE, panels, letters, save  # noqa: E402
SH = RAMP["sim", "full"]; D0, G, L0 = SH[0], SH[2], SH[3]; CS = 1.6676; OPEN = dict(mfc="white", mew=0.8)     # shades of green: full-fault simulations
NEW = 3.375 / 3.9906                                   # G / (1 - nu) of the new constants over the old ones: how D_c / sigma_n rescales
LO, HI = 0.171, 0.210                                  # highest value without, lowest with supershear events
EXP = {"T0244": (2.78, 0.415, 0.288), "T0245": (4.86, 0.415, 0.271), "T0242": (6.94, 0.458, 0.266)}; DC = 9.3
fig, ax = panels(2)

a = ax[0, 0]; n = S.run.str[2:].astype(int)
a.axvspan(LO, HI, color="#e9e9e6", lw=0, zorder=0); a.text((LO + HI) / 2, 0.63, "transition", fontsize=6, color=MUTED, ha="center")
for k, c, m, l in ((n < 440, G, "o", "normal stress 2–8 MPa"), ((n >= 440) & (n < 448), L0, "s", "µ and D$_c$ after the experiments"), (n >= 448, D0, "D", "D$_c$ 5, 6.5, 8 µm at 6.94 MPa")):
    a.plot(S.rate[k], S.vr_cs[k], m, color=c, ms=3.5, mec=c, label=l, **OPEN)
a.plot([0.254, 0.254, 0.147], [1.49, 1.485, 0.88], "^", color=MUTED, ms=3.5, mfc="white", label="TS0399, 0400, 0402 (bevelled end)")
a.axhline(1, color=RULE, lw=0.8, zorder=0); a.text(0.297, 1.01, "C$_s$", color=MUTED, ha="right"); a.text(0.017, 1.13, "2.78 MPa, D$_c$ 36 µm\n(0.90 from the gauges)", fontsize=6, va="center")
a.set(xlim=(0, 0.3), ylim=(0.6, 1.95), xlabel="(µ$_s$ − µ$_k$) σ$_n$ / D$_c$ (MPa/µm)", ylabel="Rupture speed / C$_s$", title="Steeper weakening turns it supershear"); a.legend(loc="upper left")

a = ax[0, 1]
for k, c, ls, l in (("TS0448_ev8", D0, "-", "D$_c$ 5 µm"), ("TS0449_ev8", G, "-", "D$_c$ 6.5 µm, event 8"), ("TS0449_ev7", G, (0, (3.5, 1.3)), "D$_c$ 6.5 µm, event 7"), ("TS0450_ev8", L0, "-", "D$_c$ 8 µm")):
    y, t = F[k]; a.plot(t, y, color=c, ls=ls, lw=1.1, label=l)
t = np.array([200, 260.0])
for v, l in ((1.0, "C$_s$"), (1.5, "1.5 C$_s$")):
    a.plot(t, 40 + (t - 200) * CS * v, color=MUTED, lw=0.8); a.text(262, 40 + 60 * CS * v, l, fontsize=6, color=MUTED, va="center")
a.set(xlim=(0, 340), ylim=(0, 505), xlabel="Time from the nucleation (µs)", ylabel="Position along the fault (mm)", title="Rupture fronts at 6.94 MPa"); a.legend(loc="upper left", bbox_to_anchor=(0, 1.0))

a = ax[1, 0]; q = L[(L.fault == "full") & (L.mesh_mm == 1)]
for d, c, m, l in (("none", L0, "o", "no damping"), ("solid + boundary", D0, "^", "solid + boundary damping")):
    p = q[q.damping == d]; a.plot(p.sigma_n, p.a, m, color=c, ms=3.5, label=l); a.plot(p.sigma_n, p.b_settled, m, color=c, ms=3.5, **OPEN)
a.plot([], [], "o", color=MUTED, ms=3.5, label="filled: level before, above µ$_k$"); a.plot([], [], "o", color=MUTED, mfc="white", ms=3.5, label="open: settled level after, below µ$_k$")
a.set(xlim=(1.5, 8.5), ylim=(0, 1), xlabel="Normal stress σ$_n$ (MPa)", ylabel="Distance from µ$_k$ / (µ$_s$ − µ$_k$)", title="Load record against the input friction"); a.legend(loc="upper left")

a = ax[1, 1]; rows = []
for x, (e, (sn, pre, post)) in enumerate(EXP.items()):
    for d, c, dx in (("none", L0, -0.13), ("solid + boundary", D0, 0.13)):
        p = q[q.damping == d]; p = p[p.run != "TS0446"]; aa, bb = p.a.median(), p.b_settled.median(); D = (pre - post) / (aa + bb); mk = post + bb * D
        rows.append(dict(test=e, damping=d, a=aa, b=bb, mu_s=mk + D, mu_k=mk, rate_dc9p3=D * sn / DC)); a.plot(x + dx, D * sn / DC, "o" if d == "none" else "^", color=c, ms=4.5, label=d.replace("none", "no damping").replace("boundary", "boundary damping") if x == 0 else None)
a.axhspan(LO, HI, color="#e9e9e6", lw=0, zorder=0); a.text(-0.42, (LO + HI) / 2, "transition, constants used so far", fontsize=6, color=MUTED, va="center")
a.axhspan(LO * NEW, HI * NEW, fill=False, hatch="////", ec="#cfcfca", lw=0, zorder=0); a.text(-0.42, LO * NEW - 0.004, "hatched: estimate for the new constants", fontsize=6, color=MUTED, va="top")
a.set(xlim=(-0.45, 2.45), ylim=(0, 0.3), xticks=range(3), xticklabels=[f"{e}\n{v[0]} MPa" for e, v in EXP.items()], ylabel="(µ$_s$ − µ$_k$) σ$_n$ / D$_c$ (MPa/µm)", title="With µ from the load ratios, D$_c$ 9.3 µm"); a.legend(loc="upper left")
letters(ax.flat, dx=-0.12); save(fig, HERE / "supershear"); r = pd.DataFrame(rows).round(3); r.to_csv(HERE / "friction_from_load.csv", index=False); print(r.to_string())
