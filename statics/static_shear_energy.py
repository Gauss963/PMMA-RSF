"""Static shear loading of the bonded PMMA blocks (plane strain, tatva).

Question: with the 28 MPa normal load applied, how large a shear (load-point)
displacement delta is needed for the elastic energy stored by the shear
loading to equal the heat Q of Table 4.2 in the thesis, and how is the
friction coefficient mu = |tau| / sigma_n distributed along the fault while
the fault does not slip?

Model, following cases/rsf_0255_normal_stress_16.toml and
tatva/pmma/dynamics.py (build_case_model):
  * moving block x = 0..200, y = 0..500; stationary block x = 200..345,
    y = 0..550 (mm); E = 7662 MPa, nu = 0.2; plane strain; Q4 elements.
  * normal load: uniform traction sigma_n on moving-block-back (x = 0), +x.
  * shear load: prescribed u_y = delta on moving-block-right (y = 0 edge);
    during the normal phase that edge is locked (lock_shear_edge_during_normal).
  * stationary-block-front (x = 345): u_x = 0; stationary-block-left
    (y = 550, the stop): u_y = 0.
  * the fault (x = 200, y = 0..500) is bonded: no slip, no opening. The
    interface nodes of the two blocks are merged.

The problem is linear, so u(delta) = u_A + delta u_1, with u_A the normal-load
solution (delta = 0) and u_1 the response to a unit shear displacement
alone. The energy stored by the shear loading is
    dU(delta) = U(u_A + delta u_1) - U(u_A)
              = delta u_1.K.u_A + delta^2 / 2 u_1.K.u_1,
which excludes the energy of the normal load itself. Energies are per unit
thickness in the 2D model and are multiplied by the 50 mm specimen thickness.

Units: mm, MPa, N; energy N mm (1e-3 J).
Run:  /opt/homebrew/Caskroom/miniconda/base/envs/tatva/bin/python \
          static_shear_energy.py [--mesh-size 1.0] [--plot]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import tomllib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sps  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from tatva_coloring import distance2_color_and_seeds  # noqa: E402

from tatva import Mesh, Operator, element, sparse  # noqa: E402

HERE = Path(__file__).resolve().parent
CASE = HERE.parent / "cases" / "rsf_0255_normal_stress_16.toml"
SIGMA_N = 28.0            # MPa, experiment t0153 at 28 MPa
THICKNESS = 50.0          # mm, specimen thickness
MU_S = 0.8                # static friction of the RSF cases (initial_friction)

# Heat Q of Table 4.2: 0.02 mm layer (0.01 mm per block), 4 cm x 20 cm,
# from 25 C; c_p = (0.265 + 1.39e-3 T) cal/(g K), rho = 1148 kg/m^3.
LAYER_TOTAL_MM = 0.02
PATCH_MM2 = 40.0 * 200.0
TARGETS_C = {"glass transition": 105.0, "fully molten": 210.0,
             "onset of decomposition": 270.0}


def heat_joule(t_c: float, t0_c: float = 25.0) -> float:
    rho = 1148.0                                      # kg/m^3
    mass_g = rho * (PATCH_MM2 * LAYER_TOTAL_MM * 1e-9) * 1e3
    q_per_g = 4.184 * (0.265 * (t_c - t0_c)
                       + 1.39e-3 / 2 * (t_c**2 - t0_c**2))   # J/g
    return mass_g * q_per_g


def axis(start: float, length: float, h: float) -> np.ndarray:
    n = int(round(length / h))
    return start + np.arange(n + 1) * (length / n)


def block_grid(x0, lx, y0, ly, h):
    xs, ys = axis(x0, lx, h), axis(y0, ly, h)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    coords = np.stack([X.ravel(), Y.ravel()], axis=-1)
    nx, ny = len(xs) - 1, len(ys) - 1
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    n00 = (iy * (nx + 1) + ix).ravel()
    quads = np.stack([n00, n00 + 1, n00 + nx + 2, n00 + nx + 1], axis=-1)
    return coords, quads, xs, ys


def build_mesh(h: float, case: dict):
    (mx0, my0), (mlx, mly) = case["geometry"]["moving"]["origin"], case["geometry"]["moving"]["dimensions"]
    (sx0, sy0), (slx, sly) = case["geometry"]["stationary"]["origin"], case["geometry"]["stationary"]["dimensions"]
    cm, qm, mxs, mys = block_grid(mx0, mlx, my0, mly, h)
    cs, qs, sxs, sys_ = block_grid(sx0, slx, sy0, sly, h)
    nm = cm.shape[0]
    # merge stationary interface nodes (x = sx0, y <= mly) onto moving front
    key = {(round(x, 6), round(y, 6)): i for i, (x, y) in enumerate(cm) if abs(x - (mx0 + mlx)) < 1e-9}
    s_map = np.empty(cs.shape[0], dtype=np.int64)
    new_coords = [cm]
    nxt = nm
    keep = []
    for j, (x, y) in enumerate(cs):
        k = (round(x, 6), round(y, 6))
        if k in key:
            s_map[j] = key[k]
        else:
            s_map[j] = nxt
            keep.append(j)
            nxt += 1
    coords = np.concatenate([cm, cs[keep]], axis=0)
    quads = np.concatenate([qm, s_map[qs]], axis=0)
    n_moving_quads = qm.shape[0]
    sets = {
        "moving_back": np.where(np.isclose(coords[:nm, 0], mx0))[0],
        "moving_load_edge": np.where(np.isclose(coords[:nm, 1], my0))[0],
        "fault": np.array(sorted(key.values()), dtype=np.int64),
        "stat_front": np.where(np.isclose(coords[:, 0], sx0 + slx))[0],
        "stat_stop": np.where(np.isclose(coords[:, 1], sy0 + sly))[0],
    }
    return coords, quads, n_moving_quads, sets, mys


def plane_strain_energy(op: Operator, mu: float, lmbda: float):
    def energy(u_flat):
        u = u_flat.reshape(-1, 2)
        g = op.grad(u)                          # (..., 2, 2)
        eps = 0.5 * (g + jnp.swapaxes(g, -1, -2))
        tr = eps[..., 0, 0] + eps[..., 1, 1]
        w = mu * jnp.sum(eps * eps, axis=(-2, -1)) + 0.5 * lmbda * tr**2
        return op.integrate(w)
    return energy


def assemble_stiffness(coords, quads, mu, lmbda):
    mesh = Mesh(coords=jnp.asarray(coords), elements=jnp.asarray(quads, dtype=jnp.int32))
    op = Operator(mesh, element.Quad4())
    energy = jax.jit(plane_strain_energy(op, mu, lmbda))
    n_dofs = coords.shape[0] * 2
    pattern = sparse.pattern_from_mesh(mesh, n_dofs_per_node=2)
    colors, _ = distance2_color_and_seeds(row_ptr=pattern.indptr,
                                          col_idx=pattern.indices, n_dofs=n_dofs)
    colored = sparse.ColoredMatrix.from_csr(pattern, colors=colors)
    hess = sparse.jacfwd(jax.grad(energy), colored, color_batch_size=8)
    K = hess(jnp.zeros(n_dofs)).to_csr()
    return sps.csr_matrix(K), energy


def edge_weights(coords, nodes, along: int) -> np.ndarray:
    """Tributary length of each node on a straight edge."""
    order = np.argsort(coords[nodes, along])
    s = coords[nodes[order], along]
    w = np.zeros(len(nodes))
    seg = np.diff(s)
    w[order[:-1]] += seg / 2
    w[order[1:]] += seg / 2
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-size", type=float, default=1.0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    h = args.mesh_size

    case = tomllib.loads(CASE.read_text())
    E = float(case["material"]["young_modulus"])
    nu = float(case["material"]["poisson_ratio"])
    mu_l = E / (2 * (1 + nu))
    lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))

    t0 = time.time()
    coords, quads, n_mq, sets, _ = build_mesh(h, case)
    n = coords.shape[0]
    ndof = 2 * n
    print(f"h = {h} mm: {n} nodes, {quads.shape[0]} quads, {ndof} dofs")
    K, _ = assemble_stiffness(coords, quads, mu_l, lmbda)
    print(f"  assembled K: nnz = {K.nnz}, {time.time() - t0:.1f} s")

    ux = lambda nodes: 2 * np.asarray(nodes)
    uy = lambda nodes: 2 * np.asarray(nodes) + 1
    fixed_zero = np.unique(np.concatenate([ux(sets["stat_front"]), uy(sets["stat_stop"])]))
    load_dofs = uy(sets["moving_load_edge"])
    constrained = np.unique(np.concatenate([fixed_zero, load_dofs]))
    free = np.setdiff1d(np.arange(ndof), constrained)

    # normal traction on moving-block-back, +x
    f_n = np.zeros(ndof)
    f_n[ux(sets["moving_back"])] = SIGMA_N * edge_weights(coords, sets["moving_back"], along=1)

    Kff = K[free][:, free].tocsc()
    Kfc = K[free][:, constrained]
    # symmetric ordering keeps the fill of the SPD factor low
    lu = spla.splu(Kff, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
    solve = lu.solve
    print(f"  factorised: L+U nnz = {lu.L.nnz + lu.U.nnz}, {time.time() - t0:.1f} s")

    def solve_case(force, delta):
        u = np.zeros(ndof)
        uc = np.zeros(len(constrained))
        uc[np.isin(constrained, load_dofs)] = delta
        u[constrained] = uc
        u[free] = solve(force[free] - Kfc @ uc)
        return u

    u_A = solve_case(f_n, 0.0)          # normal load, loading edge locked
    u_1 = solve_case(np.zeros(ndof), 1.0)   # unit shear displacement only
    print(f"  solved, {time.time() - t0:.1f} s")

    Ku1 = K @ u_1
    a2 = 0.5 * float(u_1 @ Ku1) * THICKNESS           # N mm / mm^2
    a1 = float(u_A @ Ku1) * THICKNESS                  # N mm / mm
    # shear force on the loading edge (reaction), N
    F_A = float((K @ u_A)[load_dofs].sum()) * THICKNESS
    F_1 = float(Ku1[load_dofs].sum()) * THICKNESS
    print(f"  dU(delta) = {a2:.6g} delta^2 + {a1:.6g} delta  [N mm, delta in mm]")
    print(f"  F(delta) = {F_A:.6g} + {F_1:.6g} delta  [N]; "
          f"F_A = shear force locked in by the normal load")

    # interface tractions: internal force of the moving block alone
    moving_mask = np.zeros(quads.shape[0], dtype=bool)
    moving_mask[:n_mq] = True
    Km, _ = assemble_stiffness(coords, quads[moving_mask], mu_l, lmbda)
    fault = sets["fault"]
    wf = edge_weights(coords, fault, along=1)
    yf = coords[fault, 1]
    order = np.argsort(yf)

    def interface(u):
        # Km u at a fault node is the force the stationary block exerts on
        # the moving block there; pressing back in -x means compression.
        f = Km @ u
        fx, fy = f[ux(fault)], f[uy(fault)]
        sig = -fx / wf                              # compression > 0
        tau = -fy / wf                              # shear resisting +y loading > 0
        return sig, tau

    results = {"mesh_size_mm": h, "sigma_n_MPa": SIGMA_N, "thickness_mm": THICKNESS,
               "dU_quadratic_Nmm_per_mm2": a2, "dU_linear_Nmm_per_mm": a1,
               "F_A_N": F_A, "F_1_N_per_mm": F_1, "targets": {}}
    profiles = {}
    for label, t_c in TARGETS_C.items():
        Q = heat_joule(t_c) * 1e3                       # N mm
        delta = (-a1 + math.sqrt(a1**2 + 4 * a2 * Q)) / (2 * a2)
        u = u_A + delta * u_1
        F = F_A + F_1 * delta
        sig, tau = interface(u)
        mu = np.abs(tau) / np.where(sig > 0, sig, np.nan)
        y_mid = (yf > 30.0) & (yf < 470.0)              # bare PMMA, y = 3..47 cm
        res = dict(T_C=t_c, Q_J=Q / 1e3, delta_mm=delta, F_kN=F / 1e3,
                   tau_mean_fault_MPa=F / (440.0 * THICKNESS),
                   sigma_n_min_MPa=float(np.nanmin(sig)), sigma_n_max_MPa=float(np.nanmax(sig)),
                   mu_max=float(np.nanmax(mu)), y_of_mu_max_mm=float(yf[np.nanargmax(mu)]),
                   mu_mean_bare=float(np.nanmean(mu[y_mid])),
                   fraction_above_mu_s=float(np.mean(mu > MU_S)))
        results["targets"][label] = res
        profiles[label] = (yf[order], sig[order], tau[order], mu[order])
        print(f"  {label:24s} T={t_c:5.0f} C  Q={Q/1e3:7.2f} J  delta={delta*1e3:7.2f} um  "
              f"F={F/1e3:7.1f} kN  mu_max={res['mu_max']:.2f} at y={res['y_of_mu_max_mm']:.0f} mm  "
              f"mu>0.8 on {100*res['fraction_above_mu_s']:.1f} %  sigma_n {res['sigma_n_min_MPa']:.1f}..{res['sigma_n_max_MPa']:.1f} MPa")
    sig0, tau0 = interface(u_A)
    profiles["normal load only"] = (yf[order], sig0[order], tau0[order],
                                    (np.abs(tau0) / sig0)[order])

    np.savez_compressed(HERE / f"fields_h{h:g}.npz", coords=coords,
                        u_A=u_A.reshape(-1, 2), u_1=u_1.reshape(-1, 2),
                        n_moving_nodes=np.int64(np.sum(coords[:, 0] <= 200.0 + 1e-9)),
                        deltas=np.array([r["delta_mm"] for r in results["targets"].values()]))
    out = HERE / f"results_h{h:g}.json"
    out.write_text(json.dumps(results, indent=2))
    np.savez(HERE / f"profiles_h{h:g}.npz",
             **{k.replace(" ", "_"): np.stack(v) for k, v in profiles.items()})
    print(f"  wrote {out.name}; total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
