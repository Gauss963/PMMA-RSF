#!/usr/bin/env python3
"""Copy case TOMLs to a finer mesh h (mm), keeping every penalty at its value per element size.

mesh_size -> h; normal/tangential penalties scale as 1/h (they are 10E/h at h = 1 mm); a fault-end
refinement, if present, becomes h/2 (it must stay below the mesh size). The stable dt follows from
the mesh and the penalties, so the step shrinks with h.
Usage: make_mesh_cases.py H OUTDIR CASE.toml [CASE.toml ...]
"""
from pathlib import Path
import re
import sys


def scale(text, h):
    def number(key):
        m = re.search(rf"^{key} = ([0-9.eE+-]+)", text, re.M)
        return float(m.group(1)) if m else None

    h0 = number("mesh_size")
    if h0 != 1.0:
        raise SystemExit(f"expected mesh_size = 1.0, found {h0}")
    sub = {"mesh_size": f"{h:g}"}
    for key in ("normal_penalty", "tangential_penalty"):
        sub[key] = f"{number(key) * h0 / h:.6g} # scaled 1/h from the h = 1 mm value"
    if number("fault_end_refinement_size") is not None:
        sub["fault_end_refinement_size"] = f"{h / 2:g}"
    for key, value in sub.items():
        text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"expected one {key} line")
    text, n = re.subn(r'^name = "([^"]+)"$', rf'name = "\1-h{h:g}"', text, flags=re.M)
    if n != 1:
        raise SystemExit("expected one name line")
    return f"# mesh h = {h:g} mm copy (scripts/make_mesh_cases.py).\n" + text


def main():
    h, out, cases = float(sys.argv[1]), Path(sys.argv[2]), map(Path, sys.argv[3:])
    out.mkdir(parents=True, exist_ok=True)
    for f in cases:
        (out / f.name.replace(".toml", f"_h{h:g}.toml")).write_text(scale(f.read_text(), h))
        print(out / f.name.replace(".toml", f"_h{h:g}.toml"))


if __name__ == "__main__":
    main()
