#!/usr/bin/env python3
"""Short-fault copies of the kt = 10E/h normal-stress sweep (cases/sn_sweep_kt10, fillet4ref05, 20 mm/s).

Geometry: Master-Thesis/figures/ch4/short-fault/short-fault.tex. Both fault-side corners of the moving
block are cut, 100 mm along the fault and 20 mm normal to it, so the fault is y = 100-400 mm (300 mm).
Friction, mesh size, penalties, platen rate and windows stay those of the full-fault case, so each pair
at the same on-fault sigma_n differs by the moving block only. What has to follow the geometry:
  - back traction = 0.6 x on-fault sigma_n (the 500 mm back loads a 300 mm fault);
  - platen stiffness per area x 196/180, so the machine stiffness K = 4900 N/mm per mm is unchanged
    (the cut leaves a 180 mm loaded face; its edge is 20 mm from the fault, beyond the 4 mm platen gap);
  - event-1 ramp x RAMP_SCALE (lower failure load); end refinement and loading stop at the new ends
    (the stop again leaves out the last 20 mm);
  - the platen stops once STOP_COVERAGE of y = 100-380 mm has slipped D_c, not all of it: a 4 mm pilot
    arrests near y = 290-330 mm, before the far end (high sigma_n, low tau there). Waiting for 100% would
    keep loading an unhealed, already weakened fault; now such a partial rupture ends the event too;
  - gauges B1, T2-T6 at y = 150, 190, 230, 270, 310, 350 mm.
Usage: make_short_fault_cases.py [OUTDIR]
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cases/sn_sweep_kt10"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cases/short_fault"
SIGMAS = (2, 3, 4, 6, 7, 8)          # on-fault sigma_n, MPa
CUT_ALONG, CUT_DEPTH = 100.0, 20.0   # mm
AREA_RATIO = (500.0 - 2 * CUT_ALONG) / 500.0
RAMP_SCALE = 0.5
STOP_COVERAGE = 0.5
GAUGES_Y = (150.0, 190.0, 230.0, 270.0, 310.0, 350.0)


def convert(text, sigma):
    def sub(key, value):
        nonlocal text
        text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"expected one {key} line, found {n}")

    ramp = float(re.search(r"^shear_displacement_s_override = ([0-9.]+)", text, re.M).group(1))
    name = re.search(r'^name = "([^"]+)"', text, re.M).group(1)
    boxes = ", ".join(f"[195.0, 200.0, {y - 3:.1f}, {y + 3:.1f}]" for y in GAUGES_Y)
    sub("name", f'"{name.replace("fillet4ref05", "short300ref05")}"')
    sub("reference", '"Master-Thesis/figures/ch4/short-fault: 300 mm fault, pair of the sn_sweep_kt10 case"')
    sub("moving_leading_fault_fillet_radius",
        f"0.0\nmoving_fault_cut_along = {CUT_ALONG}\nmoving_fault_cut_depth = {CUT_DEPTH}")
    sub("normal_stress_override", f"{sigma * AREA_RATIO:g} # on the back; {sigma} MPa mean on the 300 mm fault")
    sub("shear_loading_stiffness", f"{25.0 * 196 / 180:.6g} # same machine stiffness (25 x 196 mm) on the 180 mm face")
    if ramp > 0.0:
        sub("shear_displacement_s_override", f"{ramp * RAMP_SCALE:.4f} # {RAMP_SCALE} x the full-fault ramp")
    sub("shear_loading_stop_min_y", f"{CUT_ALONG}")
    sub("shear_loading_stop_max_y", f"{500.0 - CUT_ALONG - 20.0}")
    sub("shear_loading_stop_coverage_fraction", f"{STOP_COVERAGE} # partial ruptures count as events")
    sub("gauge_boxes", f"[{boxes}]")
    body = text[text.index("[case]"):]
    return (f"# Short fault (300 mm, both corners cut 100 x 20 mm), {sigma} MPa on the fault, 20 mm/s.\n"
            f"# Written by scripts/make_short_fault_cases.py from cases/sn_sweep_kt10; see its docstring.\n" + body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for sigma in SIGMAS:
        for kind in ("ev1", "restart"):
            src = SRC / f"lsw_q4_h1_fillet4ref05_gap4_sn{sigma}_rate20_{kind}.toml"
            dst = OUT / f"lsw_q4_h1_short300ref05_gap4_sn{sigma}_rate20_{kind}.toml"
            dst.write_text(convert(src.read_text(), sigma))
    print(f"wrote {2 * len(SIGMAS)} cases to {OUT}")


if __name__ == "__main__":
    main()
