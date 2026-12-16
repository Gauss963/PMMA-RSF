"""Plot sigma_n, tau and mu = |tau|/sigma_n along the bonded fault.

Reads profiles_h<h>.npz from static_shear_energy.py and writes
fault-profiles_h<h>.pdf in the Nature style of the thesis. Run with
/usr/bin/python3 plot_profiles.py [h].
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
STYLE = Path("/Volumes/Gauss-T7/Master-Thesis/figures/nature.mplstyle")
h = sys.argv[1] if len(sys.argv) > 1 else "0.5"
data = np.load(HERE / f"profiles_h{h}.npz")
res = json.loads((HERE / f"results_h{h}.json").read_text())

plt.style.use(STYLE)
plt.rcParams.update({"font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
                     "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold"})
cases = [("normal_load_only", "Normal load only", "0.55"),
         ("glass_transition", "Q to 105 °C", "#56B4E9"),
         ("fully_molten", "Q to 210 °C", "#0072B2"),
         ("onset_of_decomposition", "Q to 270 °C", "#D55E00")]
fig, axes = plt.subplots(3, 1, figsize=(150 / 25.4, 140 / 25.4), sharex=True,
                         constrained_layout=True)
for key, lab, c in cases:
    y, sig, tau, mu = data[key]
    tgt = res["targets"].get(key.replace("_", " "))
    if tgt:
        lab = f"{lab}: δ = {tgt['delta_mm']*1e3:.0f} µm, F = {tgt['F_kN']:.0f} kN"
    axes[0].plot(y, sig, color=c, lw=0.8, label=lab)
    axes[1].plot(y, tau, color=c, lw=0.8)
    axes[2].plot(y, mu, color=c, lw=0.8)
for ax in axes:
    ax.axvspan(0, 30, color="0.93", lw=0, zorder=0)
    ax.axvspan(470, 500, color="0.93", lw=0, zorder=0)
axes[2].axhline(0.8, color="0.3", lw=0.5, ls=(0, (3, 2)))
axes[2].text(495, 0.82, "μ$_\\mathrm{s}$ = 0.8", ha="right", va="bottom", fontsize=6, color="0.3")
axes[0].text(15, 0.98, "Teflon", transform=axes[0].get_xaxis_transform(), ha="center",
             va="top", fontsize=5.5, color="0.4")
axes[0].text(485, 0.98, "Wrap", transform=axes[0].get_xaxis_transform(), ha="center",
             va="top", fontsize=5.5, color="0.4")
axes[0].set_ylim(0, 60)
axes[0].set_ylabel("Normal stress σ$_n$ (MPa)")
axes[1].set_ylim(-5, 40)
axes[1].set_ylabel("Shear stress τ (MPa)")
axes[2].set_ylim(0, 1.0)
axes[2].set_ylabel("μ = |τ| / σ$_n$")
axes[2].set_xlim(0, 500)
axes[2].set_xlabel("Position along the fault, y (mm)")
axes[0].legend(loc="upper center", fontsize=6, ncol=2, handlelength=1.5)
for ax, letter in zip(axes, "abc"):
    ax.text(-0.09, 1.0, letter, transform=ax.transAxes, fontsize=8, fontweight="bold",
            va="top", ha="left")
out = HERE / f"fault-profiles_h{h}.pdf"
fig.savefig(out)
print("saved", out)
