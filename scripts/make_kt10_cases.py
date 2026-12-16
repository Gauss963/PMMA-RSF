#!/usr/bin/env python3
"""Copy case TOMLs with the tangential penalty raised from E/h to 10E/h (= normal penalty).

The SCEC TPV205-2D / TPV5 checks show kt = 10E/h cuts slip-rate and stress errors by ~30-60%
against kt = E/h, while 100E/h is no better. The stable dt uses max(kn, kt) and kn is already
10E/h, so the step (and cost) is unchanged.
Usage: make_kt10_cases.py SRC_DIR [SRC_DIR ...]   -> writes SRC_DIR_kt10/ beside each.
"""
from pathlib import Path
import re
import sys

KT = 76620.0  # 10 E/h at h = 1 mm, equal to normal_penalty


def convert(text):
    normal = float(re.search(r"^normal_penalty = ([0-9.eE+-]+)", text, re.M).group(1))
    if normal != KT:
        raise SystemExit(f"normal_penalty {normal} is not {KT}; check E/h before converting")
    text, n_kt = re.subn(r"^tangential_penalty = .*$", f"tangential_penalty = {KT} # 10E/h", text, flags=re.M)
    text, n_name = re.subn(r'^name = "([^"]+)"$', r'name = "\1-kt10"', text, flags=re.M)
    if n_kt != 1 or n_name != 1:
        raise SystemExit("expected one tangential_penalty and one name line")
    return "# kt = 10E/h copy (scripts/make_kt10_cases.py).\n" + text


def main():
    for src in map(Path, sys.argv[1:]):
        dst = src.with_name(src.name + "_kt10")
        dst.mkdir(exist_ok=True)
        files = sorted(src.glob("*.toml"))
        for f in files:
            (dst / f.name).write_text(convert(f.read_text()))
        print(f"wrote {len(files)} cases to {dst}")


if __name__ == "__main__":
    main()
