"""Deformed shape of the bonded blocks after shear loading, with the BCs.

Reads fields_h<h>.npz from static_shear_energy.py and writes
deformed_h<h>.pdf. Drawn in the thesis convention: y along the fault to the
right, x normal to it, pointing down the page (moving block on top).
Run with /usr/bin/python3 plot_deformed.py [h] [target-index] [scale].
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
STYLE = Path("/Volumes/Gauss-T7/Master-Thesis/figures/nature.mplstyle")
h = sys.argv[1] if len(sys.argv) > 1 else "0.5"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
# Optional: normal traction (MPa) and mean shear-to-normal ratio on the fault.
# With them, u = (sigma/28) u_A + delta u_1, delta chosen so that
# tau_bar / sigma = ratio (tau_bar from the loaded-end reaction over 50 x 5 cm);
# VMAX fixes the two colour limits (MPa).
SIGMA = float(sys.argv[4]) if len(sys.argv) > 4 else 28.0
RATIO = float(sys.argv[5]) if len(sys.argv) > 5 else None
VMAX = [float(v) for v in sys.argv[6].split(",")] if len(sys.argv) > 6 else [None, None]

f = np.load(HERE / f"fields_h{h}.npz")
coords, u_A, u_1 = f["coords"], f["u_A"], f["u_1"]
res = json.loads((HERE / f"results_h{h}.json").read_text())
label, tgt = list(res["targets"].items())[k]
if RATIO is None:
    delta = tgt["delta_mm"]
else:
    A_full = 500.0 * 50.0
    delta = (RATIO * SIGMA * A_full - SIGMA / 28.0 * res["F_A_N"]) / res["F_1_N_per_mm"]
u_A = SIGMA / 28.0 * u_A
u = u_A + delta * u_1
du = u - u_A


def grid_index(x0, lx, y0, ly, hh):
    xs = x0 + np.arange(round(lx / hh) + 1) * (lx / round(lx / hh))
    ys = y0 + np.arange(round(ly / hh) + 1) * (ly / round(ly / hh))
    lookup = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(coords)}
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    idx = np.array([lookup[(round(x, 6), round(y, 6))] for x, y in zip(X.ravel(), Y.ravel())])
    return idx.reshape(X.shape)


hh = float(h)
blocks = {"moving": grid_index(0.0, 200.0, 0.0, 500.0, hh),
          "stationary": grid_index(200.0, 145.0, 0.0, 550.0, hh)}

plt.style.use(STYLE)
plt.rcParams.update({"font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
                     "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold"})
fig, axes = plt.subplots(2, 1, figsize=(150 / 25.4, 150 / 25.4), constrained_layout=True)
fig.get_layout_engine().set(h_pad=0.06)
# Colour: shear stress, computed per block from the nodal displacements on the
# structured grid (plane strain, central differences). tau = -sigma_xy in the
# model axes, so that tau > 0 is the shear resisting the +y loading, as in the
# fault profiles. The colour range is the 1-99 % percentile, so the corner
# singularities saturate instead of setting the scale.
E_MOD, NU = 7662.0, 0.2
MU_L = E_MOD / (2 * (1 + NU))


def shear_stress(disp, idx):
    ux, uy = disp[idx, 0], disp[idx, 1]
    dux_dy, _ = np.gradient(ux, hh)            # rows: y, columns: x
    _, duy_dx = np.gradient(uy, hh)
    return -MU_L * (dux_dy + duy_dx)           # -sigma_xy, MPa


panels = ((u, "Shear stress $\\tau$ (MPa)",
           f"Normal load\n+ shear\nδ = {delta*1e3:.0f} µm"),
          (du, "Shear stress $\\Delta\\tau$ (MPa)",
           "Shear\nincrement\nonly"))
# Boundary-condition colours, chosen to stay clear of the magma field
# (black-purple-red-orange-yellow): Okabe-Ito blue for the applied traction,
# bluish green for the prescribed displacement, near-black for the supports
# (the usual drawing convention), sky blue for the fault.
C_TRACTION = "#0072B2"
C_SHEAR = "#009E73"
C_SUPPORT = "0.15"
C_FAULT = "#56B4E9"
arrow = dict(arrowstyle="-|>", lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0)
for ax, (disp, clab, tag), letter, vfix in zip(axes, panels, "ab", VMAX):
    fields = {name: shear_stress(disp, idx) for name, idx in blocks.items()}
    allv = np.concatenate([v.ravel() for v in fields.values()])
    vmin, vmax = 0.0, (vfix if vfix is not None else float(np.percentile(allv, 99)))
    print(f"{letter}: tau 1/50/99 % = {np.percentile(allv, [1, 50, 99]).round(2)} MPa")
    for name, idx in blocks.items():
        X = coords[idx, 1] + SCALE * disp[idx, 1]          # y -> page right
        Y = coords[idx, 0] + SCALE * disp[idx, 0]          # x -> page down
        pc = ax.pcolormesh(X, Y, fields[name], cmap="magma", vmin=vmin, vmax=vmax,
                           shading="gouraud", rasterized=True)
        x0, x1 = coords[idx, 0].min(), coords[idx, 0].max()
        y0, y1 = coords[idx, 1].min(), coords[idx, 1].max()
        ax.plot([y0, y1, y1, y0, y0], [x0, x0, x1, x1, x0], color="0.35",
                lw=0.4, ls=(0, (2.5, 1.5)))
    cb = fig.colorbar(pc, ax=ax, orientation="vertical", location="right",
                      fraction=0.025, aspect=30, pad=0.01, shrink=0.75,
                      extend="max")
    cb.set_label(clab, fontsize=6)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)

    # ---- boundary conditions ----
    for yy in np.linspace(25, 475, 10):
        ax.annotate("", xy=(yy, -3), xytext=(yy, -28),
                    arrowprops={**arrow, "color": C_TRACTION})
    ax.text(250, -31, f"σ$_n$ = {SIGMA:g} MPa", color=C_TRACTION, ha="center", va="bottom", fontsize=6)
    for xx in np.linspace(20, 180, 5):
        ax.annotate("", xy=(-4, xx), xytext=(-34, xx), arrowprops={**arrow, "color": C_SHEAR})
    ax.text(-19, 206, "$u_y$ = δ", color=C_SHEAR, ha="center", va="top", fontsize=6)
    for yy in np.linspace(10, 540, 23):
        ax.add_patch(Polygon([[yy, 347], [yy - 4.5, 356], [yy + 4.5, 356]], closed=True,
                             fc="none", ec=C_SUPPORT, lw=0.4))
    ax.plot([0, 550], [359, 359], color=C_SUPPORT, lw=0.4)
    ax.text(275, 363, "$u_x$ = 0", color=C_SUPPORT, ha="center", va="top", fontsize=6)
    for xx in np.linspace(208, 337, 6):
        ax.add_patch(Polygon([[552, xx], [561, xx - 4.5], [561, xx + 4.5]], closed=True,
                             fc="none", ec=C_SUPPORT, lw=0.4))
    ax.plot([564, 564], [200, 345], color=C_SUPPORT, lw=0.4)
    ax.text(569, 272, "$u_y$ = 0", color=C_SUPPORT, ha="left", va="center", fontsize=6)
    ax.plot([0, 500], [200, 200], color=C_FAULT, lw=0.9)
    ax.text(330, 197, "Bonded fault", color="white", ha="center", va="bottom", fontsize=6)
    ax.text(574, 95, tag + f"\n\nShape ×{SCALE:g}", ha="center", va="center",
            fontsize=6, color="0.25", linespacing=1.25)

    ax.set_xlim(-60, 610)
    ax.set_ylim(385, -45)                        # x points down
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm)")
    ax.set_ylabel("$x$ (mm)")
    ax.text(-0.07, 1.0, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", fontfamily="Arial", va="top", ha="left")

out = HERE / (f"deformed_h{h}.pdf" if RATIO is None else f"deformed_h{h}_s{SIGMA:g}.pdf")
fig.savefig(out, dpi=400)
print("saved", out, "delta", delta)
