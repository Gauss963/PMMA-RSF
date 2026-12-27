"""When does the rupture speed depend on the normal stress? 1 mm runs, events 3 and later, against T0244, T0245, T0242.
Usage: plot_speed_vs_normal_stress.py      reads speeds.csv (collect.py) and ../damping_comparison/damping_and_rupture.csv, the experiment read only.
R = (mu_s - mu_k) sigma_n / D_c. Speeds over the shear wave speed of the material: 1668 m/s in the runs, 1400 m/s in the experiment."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from figstyle import COL, RAMP, INK, MUTED, RULE, panels, key, letters, save  # noqa: E402
EXP = Path("/Volumes/Gauss-T7/Experiment/data"); G, O, BLUE = RAMP["sim", "full"], RAMP["sim", "short"], COL["exp", "full"]; DASH, DOT = (0, (3.5, 1.3)), (0, (1, 1.2)); LO, HI = 0.171, 0.210; DC = 9.3
S = pd.read_csv(HERE / "speeds.csv"); n = S.run.str[2:].astype(int); D = pd.read_csv(HERE.parent / "damping_comparison/damping_and_rupture.csv"); D = D[D.event >= 3]; D["vr"] = D.speed / 1667.6; D["R"] = 0.2 * D.sigma_n / DC; SIG = "Normal stress (MPa)"
X = pd.concat([pd.read_csv(EXP / f"{e}/analysis/rupture_speed_{e}_run3.csv").merge(pd.read_csv(EXP / f"{e}/analysis/friction_{e}_run3.csv")[["event", "mu_s"]], on="event").assign(sigma_n=s, test=e) for e, s in (("T0244", 2.78), ("T0245", 4.86), ("T0242", 6.94))]); X["vr"] = X.Cf_m_s / 1400
fig, ax = panels(2); a = ax[0, 0]; rng = np.random.default_rng(0)
a.plot(X.sigma_n + rng.uniform(-.12, .12, len(X)), X.vr, "o", ms=2, color=RAMP["exp", "full"][3], mec="none", zorder=1); q = X.groupby("sigma_n").vr.quantile([.25, .5, .75]).unstack(); a.errorbar(q.index, q[.5], yerr=[q[.5] - q[.25], q[.75] - q[.5]], marker="o", ms=4.5, color=BLUE, elinewidth=0.9, lw=0, zorder=4); print(q.round(2))
for k, c, m in ((n < 440, G[2], "o"), ((n >= 440) & (n < 443), G[0], "^"), ((n >= 443) & (n < 446), G[3], "v")): s = S[k].groupby("sigma_n").vr_cs.median(); a.plot(s.index, s, color=c, marker=m, ms=3.5, mfc="white", mew=0.8, lw=0.9, zorder=3)
s = S[n == 448].vr_cs.median(); a.plot(6.94, s, "D", ms=4, mfc="white", mec=G[0], mew=0.9, zorder=5); a.axhline(1, color=MUTED, lw=0.7, ls=DASH, zorder=0)
key(a, [("experiment, every event", RAMP["exp", "full"][3], None, "o", 1), ("experiment, median and quartiles", BLUE, None, "o", 1), ("simulation: same µ and D$_c$ 9.3 µm", G[2], "-", "o", 0), ("simulation: µ of each experiment, D$_c$ 9.3 µm", G[0], "-", "^", 0), ("simulation: same fracture energy", G[3], "-", "v", 0), ("simulation: D$_c$ 5 µm", G[0], None, "D", 0), ("$C_S$", MUTED, DASH, None, 0)], loc="upper left"); a.set(xlim=(1.5, 8.5), ylim=(0.4, 2.7), xlabel=SIG, ylabel="Rupture speed / $C_S$", title="Full fault")

a = ax[0, 1]; a.axvspan(LO, HI, color="#e9e9e6", lw=0, zorder=0); a.axhline(1, color=MUTED, lw=0.7, ls=DASH, zorder=0); k = S.run != "TS0446"; a.plot(S.rate[k], S.vr_cs[k], "o", ms=3, mfc="white", mec=G[2], mew=0.8)
for f, c, m in (("long", G[0], "^"), ("short", O[2], "s")): q = D[(D.fault == f) & (D.damping == "solid + boundary")].groupby("R").vr.median(); a.plot(q.index, q, m, ms=3.5, mfc="white", mec=c, mew=0.8)
q = D[(D.fault == "short") & (D.damping == "none")].groupby("R").vr.median(); a.plot(q.index, q, "s", ms=3.5, mfc="white", mec=O[4], mew=0.8)
key(a, [("full fault, no damping, every event", G[2], None, "o", 0), ("full fault, solid + boundary damping", G[0], None, "^", 0), ("short fault, no damping", O[4], None, "s", 0), ("short fault, solid + boundary damping", O[2], None, "s", 0), ("change-over of the full fault", "#d4d4d0", "-", None, 0)], loc="upper left"); a.set(xlim=(0, 0.3), ylim=(0.6, 2.1), xlabel="R = (µ$_s$ − µ$_k$) σ$_n$ / D$_c$ (MPa/µm)", ylabel="Rupture speed / $C_S$", title="Simulation: a step, not a slope")

a = ax[1, 0]; x = np.linspace(1.5, 8.5, 100); a.fill_between(x, x / HI, x / LO, color="#e9e9e6", lw=0, zorder=0)
for r, g in S[k].groupby("run"): sup = (g.vr_cs > 1).mean(); w = dict(mec=G[2] if sup < 1 else G[0], ms=4.5, mew=0.9, ls="none", fillstyle="full"); a.plot(g.sigma_n.iloc[0], g.dc_um.iloc[0] / (g.mu_s.iloc[0] - g.mu_k.iloc[0]), marker="o" if sup == 0 else "D", mfc="white" if sup == 0 else G[0] if sup == 1 else G[3], **w)
lo, hi = 2.78 / LO, 6.94 / HI; a.axhspan(lo, hi, color="#dce8f8", lw=0, zorder=-1); print("D_c / dmu between", round(lo, 1), round(hi, 1)); a.axhline(4.86 / ((LO + HI) / 2), color=BLUE, lw=0.8, ls=DASH, zorder=0); print("change-over at 4.86 MPa:", round(4.86 / ((LO + HI) / 2), 1))
key(a, [("sub-Rayleigh", G[2], None, "o", 0), ("both, from event to event", G[3], None, "D", 1), ("supershear", G[0], None, "D", 1), ("change-over", "#d4d4d0", "-", None, 0), ("change-over at 2.78–6.94 MPa", "#b9d0ee", "-", None, 0), ("change-over at 4.86 MPa", BLUE, DASH, None, 0)], loc="upper left", ncol=2); a.set(xlim=(1.5, 8.5), ylim=(0, 175), xlabel=SIG, ylabel="D$_c$ / (µ$_s$ − µ$_k$) (µm)", title="Simulation, full fault: which D$_c$ is needed")

a = ax[1, 1]
for e, c, m in (("T0242", RAMP["exp", "full"][0], "o"), ("T0245", RAMP["exp", "full"][1], "D"), ("T0244", RAMP["exp", "full"][2], "^")): g = X[X.test == e]; a.plot(g.mu_s, g.vr, m, ms=3, color=c, mec="white", mew=0.25); print(e, "corr", np.corrcoef(g.mu_s, g.vr)[0, 1].round(2))
a.axhline(1, color=MUTED, lw=0.7, ls=DASH, zorder=0); key(a, [("T0242, 6.94 MPa", RAMP["exp", "full"][0], None, "o", 1), ("T0245, 4.86 MPa", RAMP["exp", "full"][1], None, "D", 1), ("T0244, 2.78 MPa", RAMP["exp", "full"][2], None, "^", 1), ("$C_S$", MUTED, DASH, None, 0)], loc="upper left"); a.set(xlim=(0.38, 0.5), ylim=(0.4, 2.1), xlabel="Shear / normal stress before the event", ylabel="Rupture speed / $C_S$", title="Experiment, every event")
letters(ax.flat, dx=-0.12); save(fig, HERE / "speed_vs_normal_stress")
