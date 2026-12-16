"""Static shear loading of the short-fault specimen (plane strain, tatva).

Same model as static_shear_energy.py (Fig. 4.7 of the thesis): sigma_n = 28
MPa on the back of the moving block, u_y = delta on its loaded end (held at
u_y = 0 during the normal phase), u_x = 0 at x = 345, u_y = 0 at the stop;
E = 7662 MPa, nu = 0.2; 50 mm thick. Only the moving block differs: both of
its fault-side corners are cut off, each cut running 100 mm along the fault
and 20 mm normal to it, so the faces touch over y = 100..400 mm only.

The cuts are mapped onto the structured mesh as in static_fillet_gap.py (each
row of the moving block is scaled by 1 - g(y)/lx, g the recess of the fault
face). The fault y = 100..400 mm is bonded; the cut faces start with the gap
g(y) and are checked for closure (penalty contact, released in tension).
With the contact set fixed the problem is linear in delta.

Run: /opt/homebrew/Caskroom/miniconda/base/envs/tatva/bin/python \
         static_short_fault.py [--mesh-size 0.5]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import tomllib

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from static_shear_energy import (CASE, HERE, SIGMA_N, THICKNESS, MU_S, TARGETS_C,
                                 heat_joule, block_grid, assemble_stiffness,
                                 edge_weights)

CUT_ALONG = 100.0    # mm, length of each cut along the fault
CUT_DEPTH = 20.0     # mm, depth of each cut normal to the fault
FAULT_Y = (CUT_ALONG, 500.0 - CUT_ALONG)
A_FAULT = (FAULT_Y[1] - FAULT_Y[0]) * THICKNESS     # mm^2
DELTA_FULL = 1.1328220829276499   # mm, delta of Fig. 4.7 (full fault, 270 C)


def cut_recess(y, y0, ly):
    g = np.zeros_like(y)
    g += CUT_DEPTH * np.clip((y0 + CUT_ALONG - y) / CUT_ALONG, 0.0, 1.0)
    g += CUT_DEPTH * np.clip((y - (y0 + ly - CUT_ALONG)) / CUT_ALONG, 0.0, 1.0)
    return g


def build_mesh(h, case):
    (mx0, my0), (mlx, mly) = case["geometry"]["moving"]["origin"], case["geometry"]["moving"]["dimensions"]
    (sx0, sy0), (slx, sly) = case["geometry"]["stationary"]["origin"], case["geometry"]["stationary"]["dimensions"]
    cm, qm, mxs, mys = block_grid(mx0, mlx, my0, mly, h)
    cs, qs, sxs, sys_ = block_grid(sx0, slx, sy0, sly, h)
    recess = cut_recess(cm[:, 1], my0, mly)
    cm = cm.copy()
    cm[:, 0] = mx0 + (cm[:, 0] - mx0) * (1.0 - recess / mlx)
    nm = cm.shape[0]
    fault_x = mx0 + mlx
    nxm = len(mxs)
    face_m = np.arange(nxm - 1, nm, nxm)
    gap_m = fault_x - cm[face_m, 0]
    bonded = gap_m < 1e-9
    key = {round(cm[i, 1], 6): i for i in face_m[bonded]}
    s_map = np.empty(cs.shape[0], dtype=np.int64)
    keep, nxt = [], nm
    for j, (x, y) in enumerate(cs):
        if abs(x - sx0) < 1e-9 and round(y, 6) in key:
            s_map[j] = key[round(y, 6)]
        else:
            s_map[j] = nxt
            keep.append(j)
            nxt += 1
    coords = np.concatenate([cm, cs[keep]], axis=0)
    quads = np.concatenate([qm, s_map[qs]], axis=0)
    grid_m = np.arange(nm).reshape(len(mys), nxm)
    grid_s = s_map.reshape(len(sys_), len(sxs))
    stat_by_y = {round(cs[j, 1], 6): s_map[j] for j in range(cs.shape[0])
                 if abs(cs[j, 0] - sx0) < 1e-9}
    pairs = [(i, stat_by_y[round(cm[i, 1], 6)], fault_x - cm[i, 0])
             for i in face_m[~bonded] if round(cm[i, 1], 6) in stat_by_y]
    sets = {"moving_back": grid_m[:, 0], "loaded": grid_m[0, :],
            "fault": np.array(sorted(key.values()), dtype=np.int64),
            "stat_front": grid_s[:, -1], "stat_stop": grid_s[-1, :]}
    return coords, quads, qm.shape[0], sets, grid_m, grid_s, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-size", type=float, default=0.5)
    ap.add_argument("--sigma-back", type=float, default=SIGMA_N,
                    help="normal traction on the back of the moving block, MPa")
    args = ap.parse_args()
    h, sigma_back = args.mesh_size, args.sigma_back
    case = tomllib.loads(CASE.read_text())
    E = float(case["material"]["young_modulus"]); nu = float(case["material"]["poisson_ratio"])
    mu_l = E / (2 * (1 + nu)); lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))

    t0 = time.time()
    coords, quads, n_mq, sets, grid_m, grid_s, pairs = build_mesh(h, case)
    ndof = 2 * coords.shape[0]
    print(f"h = {h} mm: {coords.shape[0]} nodes, {quads.shape[0]} quads, {ndof} dofs; "
          f"{len(sets['fault'])} bonded fault nodes, {len(pairs)} cut pairs")
    K, _ = assemble_stiffness(coords, quads, mu_l, lmbda)
    print(f"  assembled K, {time.time() - t0:.1f} s")
    ux = lambda n: 2 * np.asarray(n)
    uy = lambda n: 2 * np.asarray(n) + 1
    fixed = np.unique(np.concatenate([ux(sets["stat_front"]), uy(sets["stat_stop"])]))
    load_dofs = uy(sets["loaded"])
    cons = np.unique(np.concatenate([fixed, load_dofs]))
    free = np.setdiff1d(np.arange(ndof), cons)
    sel_load = np.isin(cons, load_dofs)

    f_n = np.zeros(ndof)
    f_n[ux(sets["moving_back"])] = sigma_back * edge_weights(coords, sets["moving_back"], along=1)
    PEN = 1.0e3 * E

    def penalty(active):
        rows, cols, vals = [], [], []
        for (m, s, g), on in zip(pairs, active):
            if on:
                for d in (0, 1):
                    a, b = 2 * m + d, 2 * s + d
                    rows += [a, a, b, b]; cols += [a, b, a, b]; vals += [PEN, -PEN, -PEN, PEN]
        return sps.csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))

    def gap_force(active):
        f = np.zeros(ndof)
        for (m, s, g), on in zip(pairs, active):
            if on:
                f[2 * m] += PEN * g; f[2 * s] -= PEN * g
        return f

    def gaps(u):
        return np.array([g + u[2 * s] - u[2 * m] for m, s, g in pairs])

    cache = {}

    def factor(active):
        k = tuple(active)
        if k not in cache:
            Ka = (K + penalty(active)).tocsr()
            lu = spla.splu(Ka[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A",
                           options=dict(SymmetricMode=True))
            cache.clear()
            cache[k] = (Ka, lu, Ka[free][:, cons])
        return cache[k]

    def solve(delta, active):
        for _ in range(30):
            Ka, lu, Kfc = factor(active)
            uc = np.zeros(len(cons)); uc[sel_load] = delta
            u = np.zeros(ndof); u[cons] = uc
            u[free] = lu.solve((f_n + gap_force(active))[free] - Kfc @ uc)
            g = gaps(u)
            new = list(g < 0.0)
            if new == list(active):
                return u, active, Ka
            active = new
        raise RuntimeError("contact set did not converge")

    def energy(u, active):
        e = 0.5 * float(u @ (K @ u))
        for (m, s, g), on in zip(pairs, active):
            if on:
                e += 0.5 * PEN * ((u[2 * m] - u[2 * s] - g) ** 2 + (u[2 * m + 1] - u[2 * s + 1]) ** 2)
        return e * THICKNESS

    act = [False] * len(pairs)
    u_N, act, KaN = solve(0.0, act)
    U_N = energy(u_N, act)
    F_N = float((KaN @ u_N - f_n - gap_force(act))[load_dofs].sum()) * THICKNESS
    print(f"  normal load: {sum(act)} cut pairs closed, F0 = {F_N/1e3:.1f} kN, "
          f"tau0 = {F_N/A_FAULT:.2f} MPa, {time.time() - t0:.1f} s")

    def state(delta, active):
        u, a, Ka = solve(delta, active)
        F = float((Ka @ u - f_n - gap_force(a))[load_dofs].sum()) * THICKNESS
        return u, a, energy(u, a) - U_N, F

    moving_mask = np.zeros(quads.shape[0], dtype=bool); moving_mask[:n_mq] = True
    Km, _ = assemble_stiffness(coords, quads[moving_mask], mu_l, lmbda)
    fault = sets["fault"]; wf = edge_weights(coords, fault, along=1)
    yf = coords[fault, 1]; order = np.argsort(yf)

    def interface(u):
        f = Km @ u
        return -f[ux(fault)] / wf, -f[uy(fault)] / wf

    def summary(u, delta, dU, F, a):
        sig, tau = interface(u)
        mu = np.abs(tau) / np.where(sig > 0, sig, np.nan)
        return dict(delta_mm=delta, dU_J=dU / 1e3, F_kN=F / 1e3,
                    tau_mean_fault_MPa=F / A_FAULT,
                    mu_mean=float(np.nanmean(mu)), mu_max=float(np.nanmax(mu)),
                    y_of_mu_max_mm=float(yf[np.nanargmax(mu)]),
                    length_above_mu_s_mm=float(np.sum(wf[mu > MU_S])),
                    sigma_n_min_MPa=float(np.nanmin(sig)),
                    sigma_n_max_MPa=float(np.nanmax(sig)),
                    closed_cut_pairs=int(sum(a))), (yf[order], sig[order], tau[order], mu[order])

    # stiffness: from two shear displacements (linear when the contact set is fixed)
    _, a1, e1, F1 = state(0.5, act)
    _, a2, e2, F2 = state(1.0, a1)
    k = (F2 - F1) / 0.5
    print(f"  k = {k/1e3:.1f} kN/mm, k/A_f = {k/A_FAULT:.2f} MPa/mm")

    results = {"mesh_size_mm": h, "cut_along_mm": CUT_ALONG, "cut_depth_mm": CUT_DEPTH,
               "fault_y_mm": FAULT_Y, "sigma_back_MPa": sigma_back, "F0_kN": F_N / 1e3,
               "tau0_MPa": F_N / A_FAULT, "k_kN_per_mm": k / 1e3,
               "k_over_Af_MPa_per_mm": k / A_FAULT, "cases": {}}
    profiles, fields = {}, {}
    sig0, tau0 = interface(u_N)
    profiles["normal load only"] = (yf[order], sig0[order], tau0[order],
                                    (np.abs(tau0) / sig0)[order])

    if sigma_back == SIGMA_N:
        cases = [("same delta as full fault", DELTA_FULL)]
    else:
        # delta at which the first point of the fault reaches mu_s
        def excess(d):
            u_, a_, dU_, F_ = state(d, a2)
            return summary(u_, d, dU_, F_, a_)[0]["mu_max"] - MU_S

        d0, d1 = 0.05, 0.2
        m0, m1 = excess(d0), excess(d1)
        for _ in range(40):
            d2 = d1 - m1 * (d1 - d0) / (m1 - m0)
            d0, m0, d1, m1 = d1, m1, d2, excess(d2)
            if abs(m1) < 1e-6:
                break
        cases = [("onset of slip", d1)]
    for label, delta in cases:
        u, a, dU, F = state(delta, a2)
        res, prof = summary(u, delta, dU, F, a)
        res["sigma_n_mean_fault_MPa"] = float(np.sum(prof[1] * wf[order]) / np.sum(wf))
        results["cases"][label] = res
        profiles[label] = prof
        fields[label.replace(" ", "_")] = u.reshape(-1, 2)
        print(f"  {label}: delta = {delta*1e3:.1f} um, dU = {dU/1e3:.2f} J, tau_bar = "
              f"{res['tau_mean_fault_MPa']:.2f} MPa, sigma_bar = {res['sigma_n_mean_fault_MPa']:.2f} MPa, "
              f"mu_mean = {res['mu_mean']:.3f}, mu_max = {res['mu_max']:.3f} at y = "
              f"{res['y_of_mu_max_mm']:.1f}, closed {sum(a)}")

    if sigma_back == SIGMA_N:
        for label, t_c in TARGETS_C.items():
            Q = heat_joule(t_c) * 1e3
            d0, d1 = 0.5, 1.0
            e0, e1 = state(d0, a)[2] - Q, state(d1, a)[2] - Q
            for _ in range(40):
                d2 = d1 - e1 * (d1 - d0) / (e1 - e0)
                u, a, dU, F = state(d2, a)
                d0, e0, d1, e1 = d1, e1, d2, dU - Q
                if abs(e1) < 1e-6 * Q:
                    break
            res, prof = summary(u, d1, dU, F, a)
            res.update(T_C=t_c, Q_J=Q / 1e3)
            results["cases"][label] = res
            profiles[label] = prof
            print(f"  {label:24s} delta = {d1*1e3:7.1f} um  tau_bar = {res['tau_mean_fault_MPa']:.2f} MPa")

    tag = f"short_h{h:g}" + ("" if sigma_back == SIGMA_N else f"_s{sigma_back:g}")
    np.savez_compressed(HERE / f"fields_{tag}.npz", coords=coords, u_N=u_N.reshape(-1, 2),
                        grid_moving=grid_m, grid_stationary=grid_s, **fields)
    (HERE / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    np.savez(HERE / f"profiles_{tag}.npz",
             **{kk.replace(" ", "_"): np.stack(v) for kk, v in profiles.items()})
    print(f"  wrote results_{tag}.json; total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
