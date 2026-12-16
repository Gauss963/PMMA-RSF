"""Static shear loading, 4 mm fillet + 7 mm platen-gap geometry (plane strain).

Variant of static_shear_energy.py following runs/local-fillet4-gap7-ratio0p1
(code revision 2eba6e7, tatva/pmma/dynamics.py):
  * the moving block's two fault-side corners are rounded, R = 4 mm, mapped
    onto the structured mesh as in create_structured_quad_block (each row is
    scaled by 1 - g(y)/lx, g the recess of the fault face);
  * the fault is bonded where the faces touch in the reference geometry
    (y = 4..496 mm); the fillet nodes start with the geometric gap g(y) and
    are checked for closure afterwards;
  * the shear load is a rigid steel platen that covers the loaded end only up
    to 7 mm from the fault (x <= 193 mm): u_y = delta on those nodes, u_x free
    (shear_spring_rigid_face, shear_loading_face_gap = 7);
  * the loaded end is not held during the normal phase
    (lock_shear_edge_during_normal = false), so the normal load alone locks
    in no shear;
  * stationary block: u_x = 0 at x = 345, u_y = 0 at the stop (y = 550).

Fillet pairs that close are bonded (penalty), and released if they go into
tension; delta is found for each Q by a secant search on dU(delta) = Q, with
dU the strain energy (bulk + contact) minus that under the normal load alone.
Run: /opt/homebrew/Caskroom/miniconda/base/envs/tatva/bin/python \
         static_fillet_gap.py [--mesh-size 0.5]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import tomllib

import numpy as np
import scipy.sparse.linalg as spla

from static_shear_energy import (CASE, HERE, SIGMA_N, THICKNESS, MU_S, TARGETS_C,
                                 heat_joule, block_grid, assemble_stiffness,
                                 edge_weights)

FILLET_R = 4.0       # mm, both fault-side corners of the moving block
FACE_GAP = 7.0       # mm, platen stops this far short of the fault
A_FAULT = 440.0 * THICKNESS   # mm^2, bare fault y = 30..470 mm


def fillet_recess(y, y0, ly, r):
    g = np.zeros_like(y)
    d = np.clip(y - (y0 + ly - r), 0.0, r)          # leading end
    g += r - np.sqrt(r * r - d * d)
    d = np.clip((y0 + r) - y, 0.0, r)               # loading end
    g += r - np.sqrt(r * r - d * d)
    return g


def build_mesh(h, case):
    (mx0, my0), (mlx, mly) = case["geometry"]["moving"]["origin"], case["geometry"]["moving"]["dimensions"]
    (sx0, sy0), (slx, sly) = case["geometry"]["stationary"]["origin"], case["geometry"]["stationary"]["dimensions"]
    cm, qm, mxs, mys = block_grid(mx0, mlx, my0, mly, h)
    cs, qs, sxs, sys_ = block_grid(sx0, slx, sy0, sly, h)
    recess = fillet_recess(cm[:, 1], my0, mly, FILLET_R)
    cm = cm.copy()
    cm[:, 0] = mx0 + (cm[:, 0] - mx0) * (1.0 - recess / mlx)
    nm = cm.shape[0]
    fault_x = mx0 + mlx
    # moving fault-face nodes (last column of the grid), and their gap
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
    # stationary grid indices in the merged numbering
    grid_m = np.arange(nm).reshape(len(mys), nxm)
    grid_s = s_map.reshape(len(sys_), len(sxs))
    # fillet pairs: moving face node <-> stationary interface node at same y
    stat_face = grid_s[:, 0]
    stat_by_y = {round(cs[j, 1], 6): s_map[j] for j in range(cs.shape[0]) if abs(cs[j, 0] - sx0) < 1e-9}
    pairs = [(i, stat_by_y[round(cm[i, 1], 6)], fault_x - cm[i, 0])
             for i in face_m[~bonded] if round(cm[i, 1], 6) in stat_by_y]
    load_edge = grid_m[0, :]
    loaded = load_edge[coords[load_edge, 0] <= fault_x - FACE_GAP + 1e-9]
    sets = {"moving_back": grid_m[:, 0], "loaded": loaded,
            "fault": np.array(sorted(key.values()), dtype=np.int64),
            "stat_front": grid_s[:, -1], "stat_stop": grid_s[-1, :]}
    return coords, quads, qm.shape[0], sets, grid_m, grid_s, pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-size", type=float, default=0.5)
    h = ap.parse_args().mesh_size
    case = tomllib.loads(CASE.read_text())
    E = float(case["material"]["young_modulus"]); nu = float(case["material"]["poisson_ratio"])
    mu_l = E / (2 * (1 + nu)); lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))

    t0 = time.time()
    coords, quads, n_mq, sets, grid_m, grid_s, pairs = build_mesh(h, case)
    ndof = 2 * coords.shape[0]
    print(f"h = {h} mm: {coords.shape[0]} nodes, {quads.shape[0]} quads; "
          f"{len(pairs)} fillet pairs, {len(sets['loaded'])} loaded nodes "
          f"(x <= {coords[sets['loaded'], 0].max():.1f} mm)")
    K, _ = assemble_stiffness(coords, quads, mu_l, lmbda)
    ux = lambda n: 2 * np.asarray(n)
    uy = lambda n: 2 * np.asarray(n) + 1
    fixed = np.unique(np.concatenate([ux(sets["stat_front"]), uy(sets["stat_stop"])]))
    load_dofs = uy(sets["loaded"])

    f_n = np.zeros(ndof)
    f_n[ux(sets["moving_back"])] = SIGMA_N * edge_weights(coords, sets["moving_back"], along=1)

    import scipy.sparse as sps
    cons = np.unique(np.concatenate([fixed, load_dofs]))
    free = np.setdiff1d(np.arange(ndof), cons)
    PEN = 1.0e3 * E                       # contact penalty, N/mm per mm thickness

    def penalty_matrix(active):
        """Bond closed fillet pairs: springs on (u_m - u_s) in x and y."""
        rows, cols, vals = [], [], []
        for (m, s, g), on in zip(pairs, active):
            if not on:
                continue
            for d in (0, 1):
                a, b = 2 * m + d, 2 * s + d
                rows += [a, a, b, b]; cols += [a, b, a, b]; vals += [PEN, -PEN, -PEN, PEN]
        return sps.csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))

    def gap_force(active):
        """Closing a pair with initial gap g: spring rest length g in x."""
        f = np.zeros(ndof)
        for (m, s, g), on in zip(pairs, active):
            if on:
                f[2 * m] += PEN * g; f[2 * s] -= PEN * g
        return f

    cache = {}

    def solver(active):
        key = tuple(active)
        if key not in cache:
            Ka = (K + penalty_matrix(active)).tocsr()
            lu = spla.splu(Ka[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A",
                           options=dict(SymmetricMode=True))
            cache.clear()
            cache[key] = (Ka, lu, Ka[free][:, cons])
        return cache[key]

    def fillet_gap(u):
        return np.array([g + u[ux(s)] - u[ux(m)] for m, s, g in pairs])

    def solve_state(delta, active):
        """Equilibrium for platen displacement delta (None: platen absent)."""
        for it in range(30):
            Ka, lu, Kfc = solver(active)
            f = f_n + gap_force(active)
            u = np.zeros(ndof)
            if delta is None:      # normal phase: loaded end free -> separate system
                fr = np.setdiff1d(np.arange(ndof), fixed)
                luN = spla.splu(Ka[fr][:, fr].tocsc(), permc_spec="MMD_AT_PLUS_A",
                                options=dict(SymmetricMode=True))
                u[fr] = luN.solve(f[fr])
            else:
                # the platen meets the end where the normal load left it and
                # pushes it a further delta, rigidly
                uc = np.zeros(len(cons))
                sel = np.isin(cons, load_dofs)
                uc[sel] = U_N_FACE[np.searchsorted(load_dofs_sorted, cons[sel])] + delta
                u[cons] = uc
                u[free] = lu.solve(f[free] - Kfc @ uc)
            g = fillet_gap(u)
            new = [(gi < 0.0) if not on else (gi < 0.0) for gi, on in zip(g, active)]
            if new == list(active):
                return u, active, Ka
            active = new
        raise RuntimeError("contact set did not converge")

    def strain_energy(u, Ka, active):
        # bulk + contact springs, per unit thickness; contact springs measured
        # from their rest length g
        e = 0.5 * float(u @ (K @ u))
        for (m, s, g), on in zip(pairs, active):
            if on:
                e += 0.5 * PEN * ((u[2 * m] - u[2 * s] - g) ** 2 + (u[2 * m + 1] - u[2 * s + 1]) ** 2)
        return e

    act0 = [False] * len(pairs)
    load_dofs_sorted = np.sort(load_dofs)
    u_N, actN, KaN = solve_state(None, act0)
    U_N_FACE = u_N[load_dofs_sorted]
    U_N = strain_energy(u_N, KaN, actN) * THICKNESS
    print(f"  normal load: {sum(actN)} of {len(pairs)} fillet pairs closed, "
          f"{time.time() - t0:.1f} s")

    def state(delta, active):
        u, act, Ka = solve_state(delta, active)
        dU = strain_energy(u, Ka, act) * THICKNESS - U_N
        F = float((Ka @ u - f_n - gap_force(act))[load_dofs].sum()) * THICKNESS
        return u, act, dU, F

    moving_mask = np.zeros(quads.shape[0], dtype=bool); moving_mask[:n_mq] = True
    Km, _ = assemble_stiffness(coords, quads[moving_mask], mu_l, lmbda)
    fault = sets["fault"]; wf = edge_weights(coords, fault, along=1)
    yf = coords[fault, 1]; order = np.argsort(yf)

    def interface(u):
        f = Km @ u
        return -f[ux(fault)] / wf, -f[uy(fault)] / wf

    results = {"mesh_size_mm": h, "fillet_R_mm": FILLET_R, "face_gap_mm": FACE_GAP,
               "sigma_n_MPa": SIGMA_N, "targets": {}}
    profiles = {}
    act = actN
    fields = {}
    for label, t_c in TARGETS_C.items():
        Q = heat_joule(t_c) * 1e3
        # secant search on dU(delta) = Q
        d0, d1 = 1.0, 1.5
        _, act, e0, _ = state(d0, act); e0 -= Q
        _, act, e1, _ = state(d1, act); e1 -= Q
        for it in range(40):
            d2 = d1 - e1 * (d1 - d0) / (e1 - e0)
            u, act, e2, F = state(d2, act); e2 -= Q
            d0, e0, d1, e1 = d1, e1, d2, e2
            if abs(e2) < 1e-6 * Q:
                break
        delta = d1
        sig, tau = interface(u)
        mu = np.abs(tau) / np.where(sig > 0, sig, np.nan)
        bare = (yf > 30) & (yf < 470)
        res = dict(T_C=t_c, Q_J=Q / 1e3, delta_mm=delta, F_kN=F / 1e3,
                   tau_mean_fault_MPa=F / A_FAULT,
                   mu_mean_bare=float(np.nanmean(mu[bare])), mu_max=float(np.nanmax(mu)),
                   y_of_mu_max_mm=float(yf[np.nanargmax(mu)]),
                   fraction_above_mu_s=float(np.mean(mu > MU_S)),
                   sigma_n_max_MPa=float(np.nanmax(sig)),
                   closed_fillet_pairs=int(sum(act)))
        results["targets"][label] = res
        profiles[label] = (yf[order], sig[order], tau[order], mu[order])
        fields[label] = u.reshape(-1, 2)
        print(f"  {label:24s} Q={Q/1e3:6.2f} J  delta={delta*1e3:7.1f} um  "
              f"tau_bar={res['tau_mean_fault_MPa']:.2f} MPa  mu_bare={res['mu_mean_bare']:.2f}  "
              f"mu_max={res['mu_max']:.2f} at y={res['y_of_mu_max_mm']:.1f}  "
              f"closed pairs {sum(act)}/{len(pairs)}  sigma_n_max {res['sigma_n_max_MPa']:.1f} MPa")
    s0, t0_ = interface(u_N)
    profiles["normal load only"] = (yf[order], s0[order], t0_[order], (np.abs(t0_) / s0)[order])

    tag = f"fillet{FILLET_R:g}_gap{FACE_GAP:g}_h{h:g}"
    np.savez_compressed(HERE / f"fields_{tag}.npz", coords=coords,
                        u_N=u_N.reshape(-1, 2),
                        **{k.replace(" ", "_"): v for k, v in fields.items()},
                        grid_moving=grid_m, grid_stationary=grid_s,
                        loaded=sets["loaded"])
    (HERE / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    np.savez(HERE / f"profiles_{tag}.npz",
             **{k.replace(" ", "_"): np.stack(v) for k, v in profiles.items()})
    print(f"  wrote results_{tag}.json; total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
