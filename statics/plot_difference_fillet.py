"""Shear-stress difference: fillet4 + gap7 model minus the flat, locked model.

Both are compared at the same stored energy Q (the onset-of-decomposition
case by default), on the undeformed geometry of the fillet model. The two
meshes share the structured grid (same rows and columns); only the moving
block's rows within 4 mm of the fault ends are mapped differently, so the
fields are differenced node by node. Writes stress-difference_h<h>.pdf.
Run with /usr/bin/python3 plot_difference_fillet.py [h] [target-index].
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
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MU_L = 7662.0 / (2 * 1.2)

# ---- fillet + gap model ----
fF = np.load(HERE / f"fields_fillet4_gap7_h{h}.npz")
rF = json.loads((HERE / f"results_fillet4_gap7_h{h}.json").read_text())
label, tF = list(rF["targets"].items())[k]
cF = fF["coords"]
uF = fF[label.replace(" ", "_")]
duF = uF - fF["u_N"]
gridF = {"moving": fF["grid_moving"], "stationary": fF["grid_stationary"]}

# ---- flat model with the loaded end locked during the normal load ----
f0 = np.load(HERE / f"fields_h{h}.npz")
r0 = json.loads((HERE / f"results_h{h}.json").read_text())
c0 = f0["coords"]
t0 = r0["targets"][label]
u0 = f0["u_A"] + t0["delta_mm"] * f0["u_1"]
du0 = u0 - f0["u_A"]
hh = float(h)
lookup = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(c0)}


def grid_index(x0, lx, y0, ly):
    xs = x0 + np.arange(round(lx / hh) + 1) * (lx / round(lx / hh))
    ys = y0 + np.arange(round(ly / hh) + 1) * (ly / round(ly / hh))
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    return np.array([lookup[(round(a, 6), round(b, 6))]
                     for a, b in zip(X.ravel(), Y.ravel())]).reshape(X.shape)


grid0 = {"moving": grid_index(0.0, 200.0, 0.0, 500.0),
         "stationary": grid_index(200.0, 145.0, 0.0, 550.0)}


def shear_stress(coords, disp, idx):
    X, Y = coords[idx, 0], coords[idx, 1]
    xi = lambda a: np.gradient(a, axis=1)
    eta = lambda a: np.gradient(a, axis=0)
    xa, xb, ya, yb = xi(X), eta(X), xi(Y), eta(Y)
    det = xa * yb - xb * ya

    def grad(fld):
        fa, fb = xi(fld), eta(fld)
        return (fa * yb - fb * ya) / det, (fb * xa - fa * xb) / det

    _, dux_dy = grad(disp[idx, 0])
    duy_dx, _ = grad(disp[idx, 1])
    return -MU_L * (dux_dy + duy_dx)


plt.style.use(STYLE)
plt.rcParams.update({"font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
                     "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold"})
fig, axes = plt.subplots(2, 1, figsize=(150 / 25.4, 150 / 25.4), constrained_layout=True)
fig.get_layout_engine().set(h_pad=0.06)
panels = ((uF, u0, "Difference in $\\tau$ (MPa)"),
          (duF, du0, "Difference in $\\Delta\\tau$ (MPa)"))
C_FAULT = "#56B4E9"
for ax, (dF, d0, clab), letter in zip(axes, panels, "ab"):
    diff = {name: shear_stress(cF, dF, gridF[name]) - shear_stress(c0, d0, grid0[name])
            for name in gridF}
    allv = np.concatenate([v.ravel() for v in diff.values()])
    lim = float(np.percentile(np.abs(allv), 99))
    print(f"{letter}: diff 1/50/99 % = {np.percentile(allv, [1, 50, 99]).round(2)} MPa, "
          f"|diff| 99 % = {lim:.2f}")
    for name, idx in gridF.items():
        pc = ax.pcolormesh(cF[idx, 1], cF[idx, 0], diff[name], cmap="RdBu_r",
                           vmin=-lim, vmax=lim, shading="gouraud", rasterized=True)
        bx = np.concatenate([idx[0, :], idx[:, -1], idx[-1, ::-1], idx[::-1, 0]])
        ax.plot(cF[bx, 1], cF[bx, 0], color="0.35", lw=0.4)
    ax.plot([4, 496], [200, 200], color="0.2", lw=0.6)
    cb = fig.colorbar(pc, ax=ax, orientation="vertical", location="right",
                      fraction=0.025, aspect=30, pad=0.01, shrink=0.75, extend="both")
    cb.set_label(clab, fontsize=6)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    ax.set_xlim(-10, 560)
    ax.set_ylim(355, -10)
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm)")
    ax.set_ylabel("$x$ (mm)")
    ax.text(-0.07, 1.0, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", fontfamily="Arial", va="top", ha="left")
out = HERE / f"stress-difference_h{h}.pdf"
fig.savefig(out, dpi=400)
print("saved", out)
