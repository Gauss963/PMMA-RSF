#!/usr/bin/env python3
"""Write the normal-stress sweep cases (route 2, 4 mm platen gap, fixed LSW parameters).

Event 1 ramps the platen to a load scaled with sigma_n, later events restart with full
healing. Windows cover the expected recurrence at each rate (interval ~14.6 ms at
6.94 MPa and 20 mm/s, TS0402) plus ~10 ms for the post-event ringing.
Usage: make_sn_sweep_cases.py [OUTDIR]
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "cases/lsw_q4_h1_chamfer_gap0_t0242_rate20_ev1.toml"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cases/sn_sweep"
SIGMAS = (2, 3, 4, 6, 7, 8)
RATES = (20, 5)
GAUGES_Y = (100.0, 175.0, 250.0, 325.0, 400.0)  # T0242 gauge positions from the loading end
GEOMETRY = {
    "chamfer": ["moving_leading_chamfer_along_fault = 20.0",
                "moving_leading_chamfer_perpendicular = 5.0"],
    "fillet4": ["moving_leading_fault_fillet_radius = 4.0"],
    "fillet4ref05": ["moving_leading_fault_fillet_radius = 4.0",
                     "fault_end_refinement_size = 0.5",
                     "fault_end_refinement_growth = 1.2"],
}


def window_ms(sigma, rate):
    interval = 14.6 * sigma / 6.94 * 20.0 / rate
    return round(1.4 * interval + 10.0)


def case_text(geometry, sigma, rate, restart):
    lines = TEMPLATE.read_text().splitlines()
    tag = f"lsw-q4-h1-{geometry}-gap4-sn{sigma}-rate{rate}-{'restart' if restart else 'ev1'}"
    window = window_ms(sigma, rate) if restart else max(window_ms(sigma, rate), 25)
    seconds = window / 1e3
    boxes = ", ".join(f"[195.0, 200.0, {y - 3:.1f}, {y + 3:.1f}]" for y in GAUGES_Y)
    replace = {
        "name": f'"{tag}"',
        "reference": '"docs/note.md (2026-12-06): normal-stress sweep, fixed LSW parameters"',
        "mu_s": "0.465 # fixed across the sweep (T0242 ~0.462)",
        "mu_k": "0.265 # fixed across the sweep (T0242 run3 median)",
        "d_c": "0.0093 # fixed across the sweep (T0242 rosette_2, 9.32 um)",
        "simulation_time": f"{seconds:g}",
        "shear_phase_time": f"{seconds:g}",
        "normal_stress_override": f"{float(sigma):g}",
        "shear_loading_face_gap": "4.0",
        "shear_post_ramp_rate": f"{float(rate):g}",
        "shear_displacement_s_override": "0.0" if restart else f"{0.47 * sigma / 6.94:.4f} # TS0402 ramp scaled with sigma_n",
        "shear_ramp_time": "0.0" if restart else "0.01",
        "shear_frames_per_phase": f"{round(window * 10)} # bulk every 100 us",
        "shear_interface_frames_per_phase": f"{round(window * 1000)} # interface and gauges every 1 us",
    }
    out = [
        f"# Normal-stress sweep: sigma_n = {sigma} MPa, {rate} mm/s, {geometry} leading end, 4 mm platen gap,",
        "# mu_s/mu_k = 0.465/0.265 and D_c = 9.3 um at every sigma_n. Event 1 runs the _ev1 case; later",
        "# events restart with full healing (slurm/PMMA-LSW-F1-events.slurm). Gauge boxes: moving block,",
        "# 0-5 mm from the fault around the T0242 gauges (rosettes sit ~1 mm from the fault).",
    ]
    skip_comments = True
    for line in lines:
        if skip_comments and line.startswith("#"):
            continue
        skip_comments = False
        key = line.split("=")[0].strip()
        if key.startswith("moving_leading_chamfer"):
            if key.endswith("along_fault"):
                out.extend(GEOMETRY[geometry])
            continue
        if key in replace:
            line = f"{key} = {replace[key]}"
        out.append(line)
        if restart and key == "reset_slip_weakening_at_shear_start":
            out += ['restart_from_file = "PREVIOUS_EVENT"', "healing_fraction = 1.0"]
        if key == "checkpoint_interval_seconds":
            out.append(f"gauge_boxes = [{boxes}]")
    return "\n".join(out) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for geometry in GEOMETRY:
        for sigma in SIGMAS:
            for rate in RATES:
                for restart in (False, True):
                    name = f"lsw_q4_h1_{geometry}_gap4_sn{sigma}_rate{rate}_{'restart' if restart else 'ev1'}.toml"
                    (OUT / name).write_text(case_text(geometry, sigma, rate, restart))
    print(f"wrote {len(GEOMETRY) * len(SIGMAS) * len(RATES) * 2} cases to {OUT}")


if __name__ == "__main__":
    main()
