"""Numbers behind the supershear figure, from runs/TSxxxx: speeds.csv (every settled event, 3 to last), fronts.npz, load_ratios.csv."""
from pathlib import Path
import sys, tomllib
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RUNS = HERE.parents[1] / "runs"; S, L, F = [], [], {}
for d in sorted(RUNS.glob("TS04*")):
    r = d.name; n = int(r[2:])
    if n < 434 or not (d / f"analysis/friction_{r}.csv").exists(): continue
    c = tomllib.load(open(d / "ev1.toml", "rb")); f, s = c["friction"], c["solver"]; D = f["mu_s"] - f["mu_k"]
    e = pd.read_csv(d / f"analysis/events_{r}.csv"); e = e[e.event >= 3]; q = pd.read_csv(d / f"analysis/friction_{r}.csv"); q = q[q.event >= 3]
    fault = "short" if s.get("moving_fault_cut_along") else "full"; damp = "solid + boundary" if s.get("boundary_damping_normal") else "solid" if s.get("stiffness_damping_time") else "none"
    sn = e.normal_stress_MPa.iloc[0]; fin = (e.load_final / ((300 if fault == "short" else 500) * sn)).median(); mesh = 0.5 if 451 <= n <= 453 else 1.0
    base = dict(run=r, fault=fault, damping=damp, mesh_mm=mesh, sigma_n=sn, mu_s=f["mu_s"], mu_k=f["mu_k"], dc_um=1e3 * f["d_c"], rate=D * sn / (1e3 * f["d_c"]))
    if fault == "full" and damp == "none" and mesh == 1:
        S += [dict(base, event=int(a), vr_cs=b, vr_m_s=v) for a, b, v in zip(e.event, e.rupture_speed_cs, e.rupture_speed_m_s)]
    before, low = q.mu_s.median(), q.mu_k.median()
    L.append(dict(base, before=before, lowest=low, settled=fin, a=(before - f["mu_k"]) / D, b_lowest=(f["mu_k"] - low) / D, b_settled=(f["mu_k"] - fin) / D))
sys.path.insert(0, str(RUNS / "analysis-scripts")); import ts_run  # noqa: E402
for r, n in (("TS0448", 8), ("TS0449", 7), ("TS0449", 8), ("TS0450", 8)):
    y, a = ts_run.arrivals(RUNS / r / f"ev{n}/data/simulation.h5"); a = np.where(ts_run.early_patch(y, a), np.nan, a); F[f"{r}_ev{n}"] = np.vstack([y, 1e3 * (a - np.nanmin(a))])
pd.DataFrame(S).round(5).to_csv(HERE / "speeds.csv", index=False); pd.DataFrame(L).round(5).to_csv(HERE / "load_ratios.csv", index=False); np.savez(HERE / "fronts.npz", **F)
