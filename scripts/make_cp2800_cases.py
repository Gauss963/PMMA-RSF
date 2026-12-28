#!/usr/bin/env python3
"""Cases with the PMMA constants from Vp = 2800, Vs = 1400 m/s, rho = 1148 kg/m3 (E = 6.0 GPa, nu = 1/3).

Built from the sn_sweep_kt10 case (R = 4 mm fillet, 4 mm platen gap, 20 mm/s, kt = kn = 10E/h, LSW with full healing) and its
short-fault conversion. mu_s, mu_k come from the load record of an experiment: in the model the level before an event is
mu_k + A (mu_s - mu_k) and the settled level after it mu_k - B (mu_s - mu_k) (analysis/supershear), so A and B turn the
measured pair into the input. B depends on the boundary damping: set DAMPING, A, B together (docs/note.md).
Usage: make_cp2800_cases.py OUTDIR      writes <run>_ev1.toml and <run>_restart.toml for every run of RUNS, and runs.csv
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_short_fault_cases import convert as short_fault  # noqa: E402

E, NU, RHO = 6000.0, 1.0 / 3.0, 1.148e-9       # MPa, -, t/mm3
BETA = 3e-8                                    # s, stiffness-proportional damping
DAMPING, A, B = 0.25, 0.40, 0.26               # x rho cp on the loaded faces; A, B from the 4 mm scan (analysis/damping_floor)
TESTS = {"T0244": (2.78, 0.415, 0.288), "T0245": (4.86, 0.415, 0.271), "T0242": (6.94, 0.458, 0.266)}  # sigma_n, before, after
DC = 9.3                                       # um, T0242 rosette 2
SOFTER = 1.17                                  # platen travel to failure, this block over the E = 7.662 GPa one


def friction(before, after, a=None, b=None):
    d = (before - after) / ((A if a is None else a) + (B if b is None else b))
    mu_k = after + (B if b is None else b) * d
    return round(mu_k + d, 3), round(mu_k, 3)


def friction_at(sigma):
    """mu_s, mu_k at any sigma_n: straight lines between the three tests, constant outside them."""
    pts = sorted((v[0], friction(*v[1:])) for v in TESTS.values())
    if sigma <= pts[0][0]:
        return pts[0][1]
    for (s0, m0), (s1, m1) in zip(pts, pts[1:]):
        if sigma <= s1:
            w = (sigma - s0) / (s1 - s0)
            return tuple(round(a + w * (b - a), 3) for a, b in zip(m0, m1))
    return pts[-1][1]


def case(kind, fault, sigma, mu_s, mu_k, dc_um, damping, h=1.0, name="", window_ms=None):
    """TOML text; kind is ev1 or restart, sigma the mean normal stress on the fault."""
    text = (ROOT / f"cases/sn_sweep_kt10/lsw_q4_h1_fillet4ref05_gap4_sn7_rate20_{kind}.toml").read_text()
    if fault == "short":
        text = short_fault(text, sigma)
    full = fault == "full"
    if window_ms is None:
        window_ms = 12 + (3.6 if full else 2.7) * sigma
        window_ms = 12 + (window_ms - 12) * max(1.0, (mu_s - mu_k) / 0.291)     # a larger stress drop takes longer to reload
        window_ms = round(max(window_ms, 28) if kind == "ev1" else window_ms)
    sub = {"name": f'"{name}-{kind}"', "reference": '"docs/note.md (2026-12-27): Vp 2800, Vs 1400 m/s constants"',
           "density": RHO, "young_modulus": E, "poisson_ratio": repr(NU), "mu_s": mu_s, "mu_k": mu_k, "d_c": f"{dc_um * 1e-3:.5f}",
           "mesh_size": h, "fault_end_refinement_size": 0.5 * h, "normal_penalty": 10 * E / h, "tangential_penalty": 10 * E / h,
           "simulation_time": window_ms / 1e3, "shear_phase_time": window_ms / 1e3,
           "shear_frames_per_phase": f"{round(10 * window_ms)} # bulk every 100 us",
           "shear_interface_frames_per_phase": f"{round(1000 * window_ms)} # interface and gauges every 1 us"}
    if full:
        sub["normal_stress_override"] = sigma
    if kind == "ev1":
        sub["shear_displacement_s_override"] = f"{0.47 * sigma / 6.94 * mu_s / 0.465 * SOFTER * (1 if full else 0.5):.4f}"
    for key, value in sub.items():
        text, n = re.subn(rf"^{key} = .*$", f"{key} = {value}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"expected one {key} line, found {n}")
    options = f"stiffness_damping_time = {BETA} # s; damping ratio = pi f beta\n"
    if damping > 0:
        options += f"boundary_damping_normal = {float(damping)} # x rho cp: back and platen of the moving block\nboundary_damping_tangential = 0.0\n"
    text, n = re.subn(r"\n+\[output\]$", "\n" + options + "\n[output]", text, flags=re.M)
    if n != 1:
        raise SystemExit("expected one [output] section")
    head = f"# {fault} fault, sigma_n {sigma} MPa, mu {mu_s}/{mu_k}, D_c {dc_um} um, boundary damping {damping}, h {h} mm.\n# Written by scripts/make_cp2800_cases.py; see its docstring.\n"
    return head + text[text.index("[case]"):]


def run_list():
    """One dict per run. The platen gap (4 mm) and the fillet (R = 4 mm) are the same in all of them."""
    runs, n = [], 484
    def add(why, fault, sigma, test, dc=DC, damping=None, h=1.0, events=8, **ab):
        nonlocal n
        mu_s, mu_k = friction(*TESTS[test][1:], **ab)
        runs.append(dict(run=f"TS{n:04d}", why=why, fault=fault, sigma_n=sigma, mu_s=mu_s, mu_k=mu_k, dc_um=dc, damping=DAMPING if damping is None else damping, h=h, events=events))
        n += 1
    for t in ("T0242", "T0245", "T0244"):
        for f in ("full", "short"):
            add(f"{t} condition", f, TESTS[t][0], t)
    for s in (2.0, 3.0, 4.0, 6.0, 8.0):              # 7 MPa is the T0242 condition
        for f in ("full", "short"):
            add("normal stress; friction of T0242", f, s, "T0242")
    for d in (0.0, 1.0):
        for f in ("full", "short"):
            add("damping check; same friction", f, 6.94, "T0242", damping=d)
    for dc in (6.5, 12.0):
        add("D_c check", "full", 6.94, "T0242", dc=dc)
    for f in ("full", "short"):
        add("mesh check", f, 6.94, "T0242", h=0.5, events=8)      # 5 at first; a chained job adds 6-8

    # Wider ranges around the T0242 condition (0.633/0.342, 9.3 um), five events each: A and B are uncertain (the 4 mm check
    # drifts to 0.45/0.30), the supershear limit is an estimate, and a slow short rupture can last as long as a fast long one.
    def wide(why, fault, test, mu_s=None, mu_k=None, dc=DC):
        s, k = friction(*TESTS[test][1:])
        add(why, fault, TESTS[test][0], test, dc=dc, events=5)
        runs[-1].update(mu_s=mu_s or s, mu_k=mu_k or k)
    for v in (0.60, 0.55, 0.68):
        for f in ("full", "short"):
            wide("mu_s range", f, "T0242", mu_s=v)
    for v in (0.31, 0.37):
        for f in ("full", "short"):
            wide("mu_k range", f, "T0242", mu_k=v)
    for f, dc in (("full", 15.0), ("short", 15.0), ("short", 12.0), ("short", 6.5), ("full", 5.0), ("short", 5.0)):
        wide("D_c range", f, "T0242", dc=dc)
    for test, f, dc in (("T0245", "full", 6.5), ("T0245", "short", 6.5), ("T0245", "full", 5.0), ("T0244", "full", 5.0)):
        wide(f"D_c range at the {test} condition", f, test, dc=dc)

    # 12/28 (2 TB on zinfandel), TS0528 on: how to get a rupture speed that rises gradually with sigma_n. The speed steps up where
    # R = (mu_s - mu_k) sigma_n / D_c passes about 0.145-0.178 MPa/um. "path" is the measured friction, which changes with sigma_n.
    def scan(why, fault, sigma, dc, mu=None, h=1.0, events=5):
        nonlocal n
        mu_s, mu_k = mu or friction_at(sigma)
        runs.append(dict(run=f"TS{n:04d}", why=why, fault=fault, sigma_n=sigma, mu_s=mu_s, mu_k=mu_k, dc_um=dc, damping=DAMPING, h=h, events=events))
        n += 1
    t0242 = friction(*TESTS["T0242"][1:])
    # 1. measured friction, finer sigma_n, four D_c: does the place where the front speeds up move along the fault with sigma_n?
    for dc, full, short in ((9.3, (2.0, 3.5, 4.2, 5.5, 6.2), (2.0, 3.5, 4.2, 5.5, 6.2)),
                            (6.5, (2.0, 2.78, 3.5, 4.2, 5.5, 6.2, 8.0), (2.78, 3.5, 4.2, 5.5, 8.0)),
                            (5.0, (2.0, 3.5, 4.2, 5.5, 8.0), (2.78, 3.5, 4.2, 4.86)),
                            (12.0, (4.86, 5.5, 6.2, 8.0), (8.0,))):
        for f, sigmas in (("full", full), ("short", short)):
            for s in sigmas:
                scan("sigma_n scan; measured friction", f, s, dc)
    # 2. the same friction at every sigma_n (T0242): sigma_n alone
    for dc, f, sigmas in ((9.3, "full", (5.0, 7.5)), (9.3, "short", (5.0,)), (6.5, "full", (2.0, 3.0, 4.0, 5.0)), (6.5, "short", (3.0, 4.0, 5.0))):
        for s in sigmas:
            scan("sigma_n scan; friction of T0242", f, s, dc, mu=t0242)
    # 3. D_c = 9.3 um x sqrt(sigma_n / 6.94), 9.3 um being the T0242 value: R rises more slowly with sigma_n than at a fixed D_c;
    #    then closer sigma_n across the step at a fixed D_c
    for f in ("full", "short"):
        for s in (2.78, 4.2, 4.86, 5.5, 6.2, 8.0):
            scan("D_c grows as the root of sigma_n; measured friction", f, s, round(DC * (s / 6.94) ** 0.5, 1))
    for dc, f, sigmas in ((9.3, "full", (5.2, 5.8, 6.5)), (6.5, "full", (3.9, 4.5, 5.2)), (5.0, "full", (3.9,)), (9.3, "short", (5.8,)), (6.5, "short", (4.5,))):
        for s in sigmas:
            scan("sigma_n scan; measured friction", f, s, dc)
    # 4. D_c grows with sigma_n, so R rises slowly through the step instead of crossing it at once
    #    (3.5 and 4.86 MPa are the 5.0 and 6.5 um runs above)
    for s, R in ((2.78, 0.13), (4.2, 0.15), (5.5, 0.17), (6.2, 0.18), (6.94, 0.19), (8.0, 0.21)):
        k = friction_at(s); scan("D_c grows with sigma_n; measured friction", "full", s, round((k[0] - k[1]) * s / R, 1))
    # 5. 0.5 mm, eight events, last in the queue
    for s in (4.86, 2.78):                              # 6.94 MPa is TS0506-0507
        for f in ("full", "short"):
            scan("0.5 mm; measured friction", f, s, DC, h=0.5, events=8)
    scan("0.5 mm; measured friction", "full", 8.0, DC, h=0.5, events=8)
    return runs


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); rows = run_list()
    for r in rows:
        for kind in ("ev1", "restart"):
            text = case(kind, r["fault"], r["sigma_n"], r["mu_s"], r["mu_k"], r["dc_um"], r["damping"], r["h"], f"lsw-cp2800-{r['run'].lower()}")
            (out / f"{r['run']}_{kind}.toml").write_text(text)
    (out / "runs.csv").write_text(",".join(rows[0]) + "\n" + "".join(",".join(str(v) for v in r.values()) + "\n" for r in rows))
    print(f"wrote {2 * len(rows)} cases to {out}")


if __name__ == "__main__":
    main()
