#!/usr/bin/env python3
"""Free space: remove only the dumps (runs/TSxxxx/evN/data/simulation.h5). Everything else stays: figures, tables, toml, folders.

Usage: remove_dumps.py [TS0404-TS0483 | TSxxxx ...]            lists what would go, removes nothing
       remove_dumps.py --delete TS0404-TS0483                   removes it, after typing the number of GB shown
A run is skipped unless all of this is in place: every event completed and its copy verified, evN.toml, the 13 figures as png and
pdf, and analysis/curves_TSxxxx.pkl (redraws the figures without the dumps). Without a range: every run with dumps.
"""
from pathlib import Path
import re
import sys
RUNS = Path(__file__).resolve().parents[1] / "runs"; FIGURES = 13


def problems(run):
    out = []; ev = [d for d in run.glob("ev*") if d.is_dir()]
    for d in ev:
        status = d / "status.json"
        if not status.exists() or '"completed"' not in status.read_text(): out.append(f"{d.name} not completed")
        if not (d / ".verified").exists(): out.append(f"{d.name} not verified")
        if not (run / f"{d.name}.toml").exists(): out.append(f"no {d.name}.toml")
    for ext in ("png", "pdf"):
        n = len([f for f in (run / "analysis").glob(f"*.{ext}") if f.stat().st_size > 0])
        if n < FIGURES: out.append(f"{n} of {FIGURES} {ext}")
    pk = run / "analysis" / f"curves_{run.name}.pkl"
    if not pk.exists() or pk.stat().st_size < 1e6: out.append("no curves file")
    return out


def main():
    args = [a for a in sys.argv[1:] if a != "--delete"]; names = set()
    for a in args:
        m = re.fullmatch(r"TS(\d{4})(?:-TS(\d{4}))?", a)
        if not m: sys.exit(f"not a run or range: {a}")
        names |= {f"TS{n:04d}" for n in range(int(m[1]), int(m[2] or m[1]) + 1)}
    files, total = [], 0
    for run in sorted(RUNS.glob("TS[0-9][0-9][0-9][0-9]")):
        dumps = sorted(run.glob("ev[0-9]*/data/simulation.h5"))
        if (args and run.name not in names) or not dumps: continue
        bad = problems(run); size = sum(f.stat().st_size for f in dumps) / 1e9
        print(f"{run.name}  {len(dumps)} dumps  {size:6.1f} GB  {'SKIPPED: ' + ', '.join(bad) if bad else 'ok'}")
        if not bad: files += dumps; total += size
    print(f"{len(files)} dumps, {total:.0f} GB" + ("" if "--delete" in sys.argv else "; nothing removed"))
    if "--delete" in sys.argv and files:
        if input(f"This cannot be undone. Type {total:.0f} to remove them: ").strip() != f"{total:.0f}": sys.exit("stopped, nothing removed")
        for f in files: f.unlink()
        print("removed")


if __name__ == "__main__":
    main()
