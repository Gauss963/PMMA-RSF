"""Fig. 4.6-style plot for the 4 mm fillet + 7 mm platen-gap static model.

Reads fields_fillet4_gap7_h<h>.npz / results_*.json from static_fillet_gap.py
and writes deformed_fillet4_gap7_h<h>.pdf. Same layout and colours as
plot_deformed.py (thesis axes: y to the right, x down the page), plus the
steel platen, which stops 7 mm short of the fault, and an inset of the
loading-end fillet.
Run with /usr/bin/python3 plot_deformed_fillet.py [h] [target-index] [scale].
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

HERE = Path(__file__).resolve().parent
STYLE = Path("/Volumes/Gauss-T7/Master-Thesis/figures/nature.mplstyle")
h = sys.argv[1] if len(sys.argv) > 1 else "0.5"
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
tag = f"fillet4_gap7_h{h}"

f = np.load(HERE / f"fields_{tag}.npz")
res = json.loads((HERE / f"results_{tag}.json").read_text())
label, tgt = list(res["targets"].items())[k]
coords, u_N = f["coords"], f["u_N"]
u = f[label.replace(" ", "_")]
du = u - u_N
delta = tgt["delta_mm"]
blocks = {"moving": f["grid_moving"], "stationary": f["grid_stationary"]}
loaded = f["loaded"]

E_MOD, NU = 7662.0, 0.2
MU_L = E_MOD / (2 * (1 + NU))


def shear_stress(disp, idx):
    """-sigma_xy on a (possibly mapped) structured grid: rows ~ y, columns ~ x."""
    X, Y = coords[idx, 0], coords[idx, 1]
    xi = lambda a: np.gradient(a, axis=1)
    eta = lambda a: np.gradient(a, axis=0)
    xa, xb, ya, yb = xi(X), eta(X), xi(Y), eta(Y)
    det = xa * yb - xb * ya

    def grad(fld):
        fa, fb = xi(fld), eta(fld)
        return (fa * yb - fb * ya) / det, (fb * xa - fa * xb) / det   # d/dx, d/dy

    _, dux_dy = grad(disp[idx, 0])
    duy_dx, _ = grad(disp[idx, 1])
    return -MU_L * (dux_dy + duy_dx)


plt.style.use(STYLE)
plt.rcParams.update({"font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
                     "mathtext.it": "Helvetica:italic", "mathtext.bf": "Helvetica:bold"})
fig, axes = plt.subplots(2, 1, figsize=(150 / 25.4, 150 / 25.4), constrained_layout=True)
fig.get_layout_engine().set(h_pad=0.06)
panels = ((u, "Shear stress $\\tau$ (MPa)",
           f"Normal load\n+ shear\nδ = {delta*1e3:.0f} µm"),
          (du, "Shear stress $\\Delta\\tau$ (MPa)", "Shear\nincrement\nonly"))
C_TRACTION, C_SHEAR, C_SUPPORT, C_FAULT = "#0072B2", "#009E73", "0.15", "#56B4E9"
C_STEEL = "0.6"
arrow = dict(arrowstyle="-|>", lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0)
xload = float(coords[loaded, 0].max())          # platen edge, 7 mm short of the fault


def draw_field(ax, disp, fields, vmax):
    for name, idx in blocks.items():
        X = coords[idx, 1] + SCALE * disp[idx, 1]
        Y = coords[idx, 0] + SCALE * disp[idx, 0]
        pc = ax.pcolormesh(X, Y, fields[name], cmap="magma", vmin=0.0, vmax=vmax,
                           shading="gouraud", rasterized=True)
        # undeformed outline (fillets included)
        bx = np.concatenate([idx[0, :], idx[:, -1], idx[-1, ::-1], idx[::-1, 0]])
        ax.plot(coords[bx, 1], coords[bx, 0], color="0.35", lw=0.4, ls=(0, (2.5, 1.5)))
    return pc


for ax, (disp, clab, ptag), letter in zip(axes, panels, "ab"):
    fields = {name: shear_stress(disp, idx) for name, idx in blocks.items()}
    allv = np.concatenate([v.ravel() for v in fields.values()])
    vmax = float(np.percentile(allv, 99))
    print(f"{letter}: tau 1/50/99 % = {np.percentile(allv, [1, 50, 99]).round(2)} MPa")
    pc = draw_field(ax, disp, fields, vmax)
    cb = fig.colorbar(pc, ax=ax, orientation="vertical", location="right",
                      fraction=0.025, aspect=30, pad=0.01, shrink=0.75, extend="max")
    cb.set_label(clab, fontsize=6)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)

    # ---- boundary conditions ----
    for yy in np.linspace(25, 475, 10):
        ax.annotate("", xy=(yy, -3), xytext=(yy, -28), arrowprops={**arrow, "color": C_TRACTION})
    ax.text(250, -31, "σ$_n$ = 28 MPa", color=C_TRACTION, ha="center", va="bottom", fontsize=6)
    # steel platen on the loaded end, x = 0..193 mm
    # drawn at the deformed position of the loaded end, so it stays in contact
    yface = float(np.mean(SCALE * disp[loaded, 1]))
    ax.add_patch(Rectangle((yface - 9, 0), 8, xload, fc=C_STEEL, ec="0.3", lw=0.4))
    ax.annotate("", xy=(yface - 4, xload), xytext=(yface - 4, 200.0),
                arrowprops=dict(arrowstyle="|-|, widthA=0.15, widthB=0.15", color="0.3",
                                lw=0.4, shrinkA=0, shrinkB=0))
    ax.text(yface - 11, (xload + 200) / 2, "7 mm", color="0.3", fontsize=5.5,
            ha="right", va="center")
    for xx in np.linspace(20, 175, 5):
        ax.annotate("", xy=(yface - 10, xx), xytext=(yface - 36, xx),
                    arrowprops={**arrow, "color": C_SHEAR})
    ax.text(yface - 23, 0, "$u_y$ = δ", color=C_SHEAR, ha="center", va="bottom", fontsize=6)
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
    ax.plot([4, 496], [200, 200], color=C_FAULT, lw=0.9)
    ax.text(330, 197, "Bonded fault", color="white", ha="center", va="bottom", fontsize=6)
    ax.text(557, 95, ptag + f"\n\nShape ×{SCALE:g}", ha="center", va="center",
            fontsize=6, color="0.25", linespacing=1.25)

    ax.set_xlim(-50, 610)
    ax.set_ylim(385, -45)
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm)")
    ax.set_ylabel("$x$ (mm)")
    ax.text(-0.07, 1.0, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", fontfamily="Arial", va="top", ha="left")


out = HERE / f"deformed_{tag}.pdf"
fig.savefig(out, dpi=400)
print("saved", out, "delta", delta)
