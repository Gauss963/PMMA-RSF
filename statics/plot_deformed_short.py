"""Deformed shape of the short-fault specimen, drawn as plot_deformed.py.

Usage: plot_deformed_short.py [h] [sigma_back] [scale]. sigma_back = 4.8
(default) plots the onset of slip under the planned 4.8 MPa back traction,
with colour scales at the 99th percentile; sigma_back = 28 plots the delta
of Fig. 4.7 on its colour scales.

Reads fields_short_h<h>.npz from static_short_fault.py and writes
deformed_short_h<h>.pdf: a, shear stress under the normal load and the
delta of Fig. 4.7; b, the part added by the shear displacement. The colour
scales are those of Fig. 4.7 (99th percentile of the full-fault model), so
the two figures compare directly.
Run with /usr/bin/python3 plot_deformed_short.py [h] [scale].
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
SIGMA = sys.argv[2] if len(sys.argv) > 2 else "4.8"     # back traction, MPa
SCALE = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
TAG = f"short_h{h}" + ("" if SIGMA == "28" else f"_s{SIGMA}")
CASE_KEY = "same delta as full fault" if SIGMA == "28" else "onset of slip"
E_MOD, NU = 7662.0, 0.2
MU_L = E_MOD / (2 * (1 + NU))

f = np.load(HERE / f"fields_{TAG}.npz")
coords, u_N = f["coords"], f["u_N"]
u = f[CASE_KEY.replace(" ", "_") if SIGMA != "28" else "same_delta"]
du = u - u_N
res = json.loads((HERE / f"results_{TAG}.json").read_text())
delta = res["cases"][CASE_KEY]["delta_mm"]
blocks = {"moving": f["grid_moving"], "stationary": f["grid_stationary"]}


def shear_stress(disp, idx):
    """-sigma_xy on a structured (possibly mapped) grid: rows y, columns x."""
    x, y = coords[idx, 0], coords[idx, 1]
    ux, uy = disp[idx, 0], disp[idx, 1]
    x_e, x_x = np.gradient(x)            # d/d(row), d/d(col)
    y_e, y_x = np.gradient(y)
    det = x_x * y_e - x_e * y_x

    def dxdy(v):
        v_e, v_x = np.gradient(v)
        return (v_x * y_e - v_e * y_x) / det, (-v_x * x_e + v_e * x_x) / det

    _, dux_dy = dxdy(ux)
    duy_dx, _ = dxdy(uy)
    return -MU_L * (dux_dy + duy_dx)


def full_fault_vmax():
    """99th percentile of tau and Delta tau in the full-fault model (Fig. 4.7)."""
    g = np.load(HERE / f"fields_h{h}.npz")
    r = json.loads((HERE / f"results_h{h}.json").read_text())
    d = list(r["targets"].values())[2]["delta_mm"]
    c = g["coords"]
    lookup = {(round(a, 6), round(b, 6)): i for i, (a, b) in enumerate(c)}
    hh = float(h)

    def gi(x0, lx, y0, ly):
        xs = x0 + np.arange(round(lx / hh) + 1) * hh
        ys = y0 + np.arange(round(ly / hh) + 1) * hh
        X, Y = np.meshgrid(xs, ys, indexing="xy")
        return np.array([lookup[(round(a, 6), round(b, 6))]
                         for a, b in zip(X.ravel(), Y.ravel())]).reshape(X.shape)

    out = []
    for disp in (g["u_A"] + d * g["u_1"], d * g["u_1"]):
        vals = []
        for idx in (gi(0, 200, 0, 500), gi(200, 145, 0, 550)):
            ux, uy = disp[idx, 0], disp[idx, 1]
            vals.append((-MU_L * (np.gradient(ux, hh)[0] + np.gradient(uy, hh)[1])).ravel())
        out.append(float(np.percentile(np.concatenate(vals), 99)))
    return out


VMAX = full_fault_vmax() if SIGMA == "28" else [4.0, 2.5]   # shared with the full block at 8 MPa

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
arrow = dict(arrowstyle="-|>", lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0)
outline_m = np.array([[0, 0], [180, 0], [200, 100], [200, 400], [180, 500], [0, 500], [0, 0]])
outline_s = np.array([[200, 0], [345, 0], [345, 550], [200, 550], [200, 0]])
for ax, (disp, clab, tag), letter, vmax in zip(axes, panels, "ab", VMAX):
    fields = {n: shear_stress(disp, idx) for n, idx in blocks.items()}
    allv = np.concatenate([v.ravel() for v in fields.values()])
    if vmax is None:
        vmax = float(np.percentile(allv, 99))
    print(f"{letter}: tau 1/50/99 % = {np.percentile(allv, [1, 50, 99]).round(2)} MPa")
    for n, idx in blocks.items():
        X = coords[idx, 1] + SCALE * disp[idx, 1]
        Y = coords[idx, 0] + SCALE * disp[idx, 0]
        pc = ax.pcolormesh(X, Y, fields[n], cmap="magma", vmin=0.0, vmax=vmax,
                           shading="gouraud", rasterized=True)
    for ol in (outline_m, outline_s):
        ax.plot(ol[:, 1], ol[:, 0], color="0.35", lw=0.4, ls=(0, (2.5, 1.5)))
    cb = fig.colorbar(pc, ax=ax, orientation="vertical", location="right",
                      fraction=0.025, aspect=30, pad=0.01, shrink=0.75, extend="max")
    cb.set_label(clab, fontsize=6)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)

    for yy in np.linspace(25, 475, 10):
        ax.annotate("", xy=(yy, -3), xytext=(yy, -28), arrowprops={**arrow, "color": C_TRACTION})
    ax.text(250, -31, f"σ$_n$ = {SIGMA} MPa", color=C_TRACTION, ha="center", va="bottom", fontsize=6)
    for xx in np.linspace(20, 160, 5):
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
    ax.plot([100, 400], [200, 200], color=C_FAULT, lw=0.9)
    ax.text(250, 197, "Bonded fault", color="white", ha="center", va="bottom", fontsize=6)
    ax.text(574, 95, tag + f"\n\nShape ×{SCALE:g}", ha="center", va="center",
            fontsize=6, color="0.25", linespacing=1.25)
    ax.set_xlim(-60, 610)
    ax.set_ylim(385, -45)
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm)")
    ax.set_ylabel("$x$ (mm)")
    ax.text(-0.07, 1.0, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", fontfamily="Arial", va="top", ha="left")

out = HERE / f"deformed_{TAG}.pdf"
fig.savefig(out, dpi=400)
print("saved", out, "delta", delta)
