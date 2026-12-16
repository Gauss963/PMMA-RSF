#!/usr/bin/env python3
"""Normal-stress sweep with sigma_n-dependent friction (R = 4 mm fillet, 0.5 mm end refinement, 20 mm/s).

The fixed-parameter sweep (make_sn_sweep_cases.py) gives Vr ~0.89 Cs at every sigma_n, while the
experiments go 0.67 -> 0.87 -> 1.24 Cs. Two levers, separately and together:
  mu   : experimental mu_s/mu_k at each sigma_n (run3 medians), D_c = 9.3 um.
  gc   : mu_s/mu_k fixed at 0.465/0.265, D_c scaled so G_c = 0.5 (mu_s - mu_k) sigma_n D_c stays at its
         6.94 MPa value (D_c = 9.3 um there).
  mugc : experimental mu_s/mu_k and the same constant G_c (D_c = 9.3 um at 6.94 MPa).
  dcX  : experimental mu_s/mu_k at 6.94 MPa with D_c = X um ("p" for the decimal point), to find the
         D_c below which the repeated events settle on supershear (TS0400: 1.49 Cs at Xc ~ half of 9.3 um's).
Usage: make_sn_friction_cases.py [OUTDIR]
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_sn_sweep_cases import ROOT, case_text, window_ms  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cases/sn_friction"
RATE = 20
EXPERIMENT = {2.78: (0.415, 0.288), 4.86: (0.415, 0.271), 6.94: (0.462, 0.265)}  # T0244, T0245, T0242
FIXED = (0.465, 0.265)
DC_REF, SIGMA_REF = 9.3e-3, 6.94
GC_REF = {"fixed": (FIXED[0] - FIXED[1]) * SIGMA_REF * DC_REF,
          "experiment": (EXPERIMENT[SIGMA_REF][0] - EXPERIMENT[SIGMA_REF][1]) * SIGMA_REF * DC_REF}


DC_SCAN = {"dc5": 6.94, "dc6p5": 6.94, "dc8": 6.94}


def parameters(variant, sigma):
    if variant.startswith("dc"):
        mu_s, mu_k = EXPERIMENT[sigma]
        return mu_s, mu_k, float(variant[2:].replace("p", ".")) * 1e-3
    mu_s, mu_k = FIXED if variant == "gc" else EXPERIMENT[sigma]
    if variant == "mu":
        d_c = DC_REF
    else:
        d_c = GC_REF["fixed" if variant == "gc" else "experiment"] / ((mu_s - mu_k) * sigma)
    return mu_s, mu_k, d_c


def text(variant, sigma, restart):
    mu_s, mu_k, d_c = parameters(variant, sigma)
    body = case_text("fillet4ref05", sigma, RATE, restart)
    tag = f"lsw-q4-h1-fillet4ref05-gap4-{variant}-sn{sigma:g}-rate{RATE}-{'restart' if restart else 'ev1'}"
    # Larger D_c slows nucleation: give the window 30% more room than the fixed sweep.
    window = round(1.3 * (window_ms(sigma, RATE) if restart else max(window_ms(sigma, RATE), 25)))
    seconds = window / 1e3
    sub = {
        "name": f'"{tag}"',
        "reference": '"docs/note.md (2026-12-13): sigma_n sweep with sigma_n-dependent friction"',
        "mu_s": f"{mu_s:g}",
        "mu_k": f"{mu_k:g}",
        "d_c": f"{d_c:.5f} # {d_c * 1e3:.1f} um",
        "simulation_time": f"{seconds:g}",
        "shear_phase_time": f"{seconds:g}",
        "shear_frames_per_phase": f"{round(window * 10)} # bulk every 100 us",
        "shear_interface_frames_per_phase": f"{round(window * 1000)} # interface and gauges every 1 us",
    }
    if not restart:
        sub["shear_displacement_s_override"] = f"{0.47 * sigma / 6.94 * mu_s / 0.465:.4f} # scaled with sigma_n mu_s"
    out = [f"# sigma_n-dependent friction ({variant}): sigma_n = {sigma:g} MPa, mu_s/mu_k = {mu_s:g}/{mu_k:g},"
           f" D_c = {d_c * 1e3:.1f} um. See scripts/make_sn_friction_cases.py."]
    for line in body.splitlines():
        if line.startswith("#"):
            continue
        key = line.split("=")[0].strip()
        if key in sub:
            line = f"{key} = {sub[key]}"
        out.append(line)
    return "\n".join(out) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    runs = [(v, s) for v in ("mu", "gc", "mugc") for s in EXPERIMENT] + list(DC_SCAN.items())
    for variant, sigma in runs:
        if True:
            for restart in (False, True):
                name = f"lsw_q4_h1_fillet4ref05_gap4_{variant}_sn{sigma:g}_rate{RATE}_{'restart' if restart else 'ev1'}.toml"
                (OUT / name).write_text(text(variant, sigma, restart))
                n += 1
            mu_s, mu_k, d_c = parameters(variant, sigma)
            print(f"{variant:5s} sn {sigma:5.2f}  mu {mu_s:.3f}/{mu_k:.3f}  Dc {d_c * 1e3:5.1f} um")
    print(f"wrote {n} cases to {OUT}")


if __name__ == "__main__":
    main()
