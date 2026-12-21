#!/usr/bin/env python3
"""Damped copies of the full- and short-fault normal-stress sweeps (R = 4 mm fillet, kt = 10E/h, 20 mm/s).

Adds stiffness_damping_time = BETA to the cases of TS0434-TS0439 (cases/sn_sweep_kt10, fillet4ref05)
and TS0454-TS0459 (cases/short_fault); nothing else changes, so every run pairs with its undamped one.
The damping ratio is pi * f * BETA. With NORMAL (and TANGENTIAL) it also adds the dashpots on the loaded
faces of the moving block, boundary_damping_normal / _tangential, in units of rho cp / rho cs, and writes
to cases/damped_boundary. See docs/note.md for how the values were chosen.
Usage: make_damped_cases.py [BETA_SECONDS [NORMAL [TANGENTIAL [OUTDIR]]]]
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BETA = sys.argv[1] if len(sys.argv) > 1 else "3e-8"
NORMAL = sys.argv[2] if len(sys.argv) > 2 else "0"
TANGENTIAL = sys.argv[3] if len(sys.argv) > 3 else "0"
BOUNDARY = float(NORMAL) > 0.0 or float(TANGENTIAL) > 0.0
SUFFIX = "damped_boundary" if BOUNDARY else "damped"
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "cases" / SUFFIX
SOURCES = (("sn_sweep_kt10", "fillet4ref05"), ("short_fault", "short300ref05"))
SIGMAS = (2, 3, 4, 6, 7, 8)


def damped(text):
    if "stiffness_damping_time" in text:
        raise SystemExit("source case is already damped")
    text, names = re.subn(r'^name = "([^"]+)"$', rf'name = "\1-{SUFFIX.replace("_", "-")}"', text, flags=re.M)
    options = f"stiffness_damping_time = {BETA} # s; damping ratio = pi f beta\n"
    if BOUNDARY:
        options += (f"boundary_damping_normal = {float(NORMAL)} # x rho cp: back and platen of the moving block\n"
                    f"boundary_damping_tangential = {float(TANGENTIAL)} # x rho cs: back, along the fault\n")
    text, sections = re.subn(r"^\[output\]$", options + "\n[output]", text, flags=re.M)
    if names != 1 or sections != 1:
        raise SystemExit("expected one name line and one [output] section")
    return "# Damped copy (scripts/make_damped_cases.py).\n" + text.replace("\n\nstiffness_", "\nstiffness_")


def main():
    if not float(BETA) > 0.0:
        raise SystemExit("BETA must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    for folder, geometry in SOURCES:
        for sigma in SIGMAS:
            for kind in ("ev1", "restart"):
                name = f"lsw_q4_h1_{geometry}_gap4_sn{sigma}_rate20_{kind}.toml"
                source = ROOT / "cases" / folder / name
                (OUT / name.replace(".toml", f"_{SUFFIX}.toml")).write_text(damped(source.read_text()))
    print(f"wrote {2 * len(SIGMAS) * len(SOURCES)} cases to {OUT}")


if __name__ == "__main__":
    main()
