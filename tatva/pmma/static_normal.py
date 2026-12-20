"""Static equilibrium of the normal-loading phase for the two-block contact model.

The explicit normal ramp leaves undamped standing waves (local sigma_n swinging by
several MPa long after the ramp). Solving the end-of-normal-loading state as a
static equilibrium instead gives the shear phase a clean initial condition.

The equations are exactly those of ``run_simulation_dumped``: plane-strain linear
elasticity of both blocks, node-to-node penalty contact (normal kn * overlap,
tangential kt * (relative tangential displacement - plastic slip)), the full normal
traction, Dirichlet supports, and the shear-loading face either locked (uy = 0) or
held by the rigid-platen spring with the actuator at zero. Coulomb sliding where the
stuck solution exceeds mu_s * sigma_n (in practice the contact ends) and opening
contact are resolved by an active-set iteration; the static strength is the
undamaged mu_s profile.
"""

from __future__ import annotations

import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from tatva import Mesh, sparse
from tatva_coloring import distance2_color_and_seeds


def _block_stiffness(block, material, dimension: int = 2) -> sps.csr_matrix:
    """Stiffness of one block (plane strain in 2-D), assembled from the solver's energy
    density."""
    mu, lmbda = float(material.mu), float(material.lmbda)
    operator = block.operator

    def energy(u_flat):
        grad_u = operator.grad(u_flat.reshape(-1, dimension))
        eps = 0.5 * (grad_u + jnp.swapaxes(grad_u, -1, -2))
        density = mu * jnp.einsum("...ij,...ij->...", eps, eps) + 0.5 * lmbda * jnp.trace(
            eps, axis1=-2, axis2=-1
        ) ** 2
        return operator.integrate(density)

    n_dofs = dimension * block.n_nodes
    with jax.enable_x64(True):
        mesh = Mesh(coords=jnp.asarray(block.mesh.coords, dtype=jnp.float64),
                    elements=jnp.asarray(block.mesh.elements, dtype=jnp.int32))
        pattern = sparse.pattern_from_mesh(mesh, n_dofs_per_node=dimension)
        colors, _ = distance2_color_and_seeds(row_ptr=pattern.indptr, col_idx=pattern.indices,
                                              n_dofs=n_dofs)
        colored = sparse.ColoredMatrix.from_csr(pattern, colors=colors)
        hessian = sparse.jacfwd(jax.grad(energy), colored, color_batch_size=8)
        matrix = hessian(jnp.zeros(n_dofs, dtype=jnp.float64)).to_csr()
    return sps.csr_matrix(matrix)


def _linear_solve(matrix, rhs, sliding_rows=None, sliding_columns=None):
    """Solve (matrix + sliding_rows @ sliding_columns.T) x = rhs directly.

    ``matrix`` is symmetric; the Coulomb coupling of sliding pairs is the (sparse, one column
    per pair) low-rank term. SuperLU is the default. It uses 32-bit indices and an unsymmetric
    factorisation, which runs out of memory at a few million dofs (h = 0.25 mm, 5.8 M dofs, on a
    30 GB node), so PMMA_STATIC_LINEAR_SOLVER=cholmod selects a 64-bit supernodal Cholesky with
    the low-rank term added by the Woodbury identity.
    """
    coupled = sliding_rows is not None and sliding_rows.shape[1] > 0
    if os.environ.get("PMMA_STATIC_LINEAR_SOLVER", "superlu") != "cholmod":
        if coupled:
            matrix = (matrix + sliding_rows @ sliding_columns.T).tocsc()
        return spla.spsolve(matrix, rhs)
    asymmetry = abs(matrix - matrix.T).max()
    if asymmetry > 1.0e-12 * abs(matrix).max():
        raise ValueError(f"CHOLMOD needs a symmetric matrix (asymmetry {asymmetry:.3e}).")
    from sksparse.cholmod import cho_factor  # scikit-sparse >= 0.5
    matrix = sps.csc_matrix(matrix)
    matrix.indices = matrix.indices.astype(np.int64)
    matrix.indptr = matrix.indptr.astype(np.int64)
    return _woodbury_solve(cho_factor(matrix).solve, rhs, sliding_rows, sliding_columns)


def _woodbury_solve(solve, rhs, rows, columns):
    """Solve (A + rows @ columns.T) x = rhs given ``solve`` for A."""
    x = solve(rhs)
    if rows is None or rows.shape[1] == 0:
        return x
    response = np.column_stack([solve(rows[:, [j]].toarray().ravel())
                                for j in range(rows.shape[1])])
    small = np.eye(rows.shape[1]) + columns.T @ response
    return x - response @ np.linalg.solve(small, columns.T @ x)


def solve_static_normal_phase(model: dict[str, Any], config, *, max_iterations: int = 100,
                              actuator_displacement: float = 0.0,
                              plastic_slip: np.ndarray | None = None) -> dict[str, Any]:
    """Return the static end-of-normal-loading state as float64 arrays.

    ``actuator_displacement`` (rigid-platen spring only) adds a static shear preload,
    used for diagnostics such as where the stuck fault first reaches mu_s.
    ``plastic_slip`` gives stuck pairs a stress-free tangential offset (restart from a
    previous event on a healed fault); sliding pairs replace it by the Coulomb value.
    """
    if int(config.dimension) == 3 and config.element_type == "hex8":
        return _solve_static_normal_phase_3d(
            model, config, max_iterations=max_iterations,
            actuator_displacement=actuator_displacement, plastic_slip=plastic_slip)
    if int(config.dimension) != 2:
        raise NotImplementedError("The static normal phase is implemented for 2-D and hex8 models.")
    if model["normal_loading_mode"] != "stress":
        raise NotImplementedError("The static normal phase requires normal_loading_mode='stress'.")
    if model["shear_loading_mode"] == "spring-displacement" and not model["shear_spring_rigid_face"]:
        if not config.lock_shear_edge_during_normal:
            raise NotImplementedError(
                "A static normal phase with a spring needs shear_spring_rigid_face=true "
                "(or a locked shear edge)."
            )
    moving, stationary = model["moving"], model["stationary"]
    offset = 2 * moving.n_nodes
    total = offset + 2 * stationary.n_nodes
    stiffness = sps.block_diag(
        [_block_stiffness(moving, model["moving_material"]),
         _block_stiffness(stationary, model["stationary_material"])],
        format="csr",
    )

    master = np.asarray(model["master_nodes"], dtype=np.int64)
    slave = np.asarray(model["slave_nodes"], dtype=np.int64)
    weights = np.asarray(model["interface_weights"], dtype=np.float64)
    kn = float(model["penalty_n"])
    kt = np.asarray(model["penalty_t"], dtype=np.float64)
    # Static strength of the (healed) fault: mu_k + h (mu_s - mu_k).
    healing = float(model.get("healing_fraction", 1.0))
    mu_k = np.asarray(model["mu_k_profile"], dtype=np.float64)
    mu_s = mu_k + healing * (np.asarray(model["mu_s_profile"], dtype=np.float64) - mu_k)
    mx, my = 2 * master, 2 * master + 1
    sx, sy = offset + 2 * slave, offset + 2 * slave + 1
    force = np.asarray(model["force_normal"], dtype=np.float64)
    gap = np.asarray(model["interface_initial_gap"], dtype=np.float64)
    stuck_offset = np.zeros(master.size) if plastic_slip is None else np.asarray(plastic_slip, dtype=np.float64)

    # Degrees of freedom: Dirichlet supports, plus the shear face (locked, or one rigid platen).
    fixed = set(np.asarray(model["fixed_dofs"], dtype=np.int64).tolist())
    face = np.asarray(model["moving_shear_loading_dofs"], dtype=np.int64)
    rigid_face = (model["shear_loading_mode"] == "spring-displacement"
                  and model["shear_spring_rigid_face"] and not config.lock_shear_edge_during_normal)
    if config.lock_shear_edge_during_normal:
        fixed.update(np.asarray(model["moving_shear_edge_dofs"], dtype=np.int64).tolist())
    free = np.setdiff1d(np.arange(total), np.fromiter(fixed, dtype=np.int64))
    # Map full dofs -> reduced columns; every face dof of a rigid platen shares one column.
    column = np.full(total, -1, dtype=np.int64)
    column[free] = np.arange(free.size)
    if rigid_face:
        column[face] = column[face[0]]
        used = np.unique(column[column >= 0])
        remap = np.full(column.max() + 1, -1, dtype=np.int64)
        remap[used] = np.arange(used.size)
        column[column >= 0] = remap[column[column >= 0]]
    n_reduced = int(column.max()) + 1
    rows = np.flatnonzero(column >= 0)
    transform = sps.csr_matrix((np.ones(rows.size), (rows, column[rows])), shape=(total, n_reduced))

    reduced_elastic = (transform.T @ stiffness @ transform).tocsr()
    spring = 0.0
    if rigid_face:
        spring = float(model["shear_loading_stiffness"]) * float(np.sum(model["force_shear_unit"]))
    in_contact = gap <= 0.0
    sliding = np.zeros(master.size, dtype=bool)
    direction = np.zeros(master.size)
    history = []
    for iteration in range(1, max_iterations + 1):
        # Contact stiffness for the current state (internal force = K_c u).
        r, c, v = [], [], []
        def add(rows_, cols_, vals):
            r.append(rows_); c.append(cols_); v.append(vals)
        normal = weights * kn * in_contact
        for a, b, s in ((mx, mx, 1), (mx, sx, -1), (sx, mx, -1), (sx, sx, 1)):
            add(a, b, s * normal)
        stick = in_contact & ~sliding
        tangential = weights * kt * stick
        for a, b, s in ((my, my, 1), (my, sy, -1), (sy, my, -1), (sy, sy, 1)):
            add(a, b, s * tangential)
        # Sliding: tau = direction * mu_s * kn * overlap, a non-symmetric coupling.
        slide = weights * mu_s * kn * direction * (in_contact & sliding)
        pairs = np.flatnonzero(slide)
        count = np.arange(pairs.size)
        ones = np.ones(pairs.size)
        slide_rows = sps.csr_matrix(
            (np.concatenate((slide[pairs], -slide[pairs])),
             (np.concatenate((my[pairs], sy[pairs])), np.tile(count, 2))), shape=(total, pairs.size))
        slide_columns = sps.csr_matrix(
            (np.concatenate((ones, -ones)),
             (np.concatenate((mx[pairs], sx[pairs])), np.tile(count, 2))), shape=(total, pairs.size))
        contact = sps.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                                 shape=(total, total))
        matrix = (reduced_elastic + transform.T @ contact @ transform).tocsc()
        if rigid_face:
            platen = int(column[face[0]])
            matrix = matrix + sps.csc_matrix(([spring], ([platen], [platen])), shape=matrix.shape)
        # Overlap = u_mx - u_sx - gap: the gap of active pairs moves to the right-hand side.
        rhs = force.copy()
        if rigid_face and actuator_displacement:
            # Spring force k (u_a - u_face): the u_a part is an external load on the platen.
            rhs[face] += spring * actuator_displacement / face.size
        np.add.at(rhs, mx, normal * gap)
        np.add.at(rhs, sx, -normal * gap)
        np.add.at(rhs, my, slide * gap)
        np.add.at(rhs, sy, -slide * gap)
        np.add.at(rhs, my, tangential * stuck_offset)   # stuck: tau = kt (tangent - stuck_offset)
        np.add.at(rhs, sy, -tangential * stuck_offset)
        q = _linear_solve(matrix, transform.T @ rhs, (transform.T @ slide_rows).tocsc(),
                          (transform.T @ slide_columns).tocsc())
        u = transform @ q
        overlap = u[mx] - u[sx] - gap
        tangent = u[my] - u[sy]
        sigma = kn * overlap
        trial = kt * (tangent - stuck_offset)
        new_contact = overlap > 0.0
        new_sliding = new_contact & (np.abs(trial) > mu_s * sigma)
        new_direction = np.where(new_sliding, np.sign(trial), 0.0)
        history.append({"iteration": iteration, "open": int((~new_contact).sum()),
                        "sliding": int(new_sliding.sum())})
        if (np.array_equal(new_contact, in_contact) and np.array_equal(new_sliding, sliding)
                and np.array_equal(new_direction, direction)):
            break
        in_contact, sliding, direction = new_contact, new_sliding, new_direction
    else:
        raise RuntimeError(f"Static normal phase did not converge in {max_iterations} iterations: {history[-3:]}")

    sigma = np.where(in_contact, sigma, 0.0)  # open pairs carry no traction
    tau = np.where(sliding, direction * mu_s * sigma, kt * (tangent - stuck_offset)) * in_contact
    plastic = np.where(sliding, tangent - tau / kt, stuck_offset)
    residual = stiffness @ u + contact @ u + slide_rows @ (slide_columns.T @ u) - rhs
    if rigid_face:
        residual[face] += spring * u[face[0]] / face.size
    free_residual = transform.T @ residual
    ratio = np.where(sigma > 0.0, np.abs(tau) / np.where(sigma > 0.0, sigma, 1.0), 0.0)
    return {
        "u": u,
        "plastic_slip": plastic,
        "cumulative_slip": np.abs(plastic),
        "sigma_n": sigma,
        "tau": tau,
        "tau_over_sigma": ratio,
        "sliding_nodes": int(sliding.sum()),
        "open_nodes": int((~in_contact).sum()),
        "iterations": len(history),
        "relative_residual": float(np.linalg.norm(free_residual) / max(np.linalg.norm(transform.T @ force), 1e-30)),
        "loading_face_displacement": float(np.mean(u[face])),
    }


def _solve_static_normal_phase_3d(model: dict[str, Any], config, *, max_iterations: int,
                                  actuator_displacement: float,
                                  plastic_slip: np.ndarray | None) -> dict[str, Any]:
    """Hexahedral 3-D counterpart of solve_static_normal_phase: the same equations
    with a tangential slip vector (y, z). Sliding pairs carry mu_s sigma_n along the
    direction of their trial traction; the active set iterates until the open,
    sliding and direction sets stop changing (directions to 1e-10)."""
    if model["normal_loading_mode"] != "stress":
        raise NotImplementedError("The static normal phase requires normal_loading_mode='stress'.")
    if model["shear_loading_mode"] == "spring-displacement" and not model["shear_spring_rigid_face"]:
        if not config.lock_shear_edge_during_normal:
            raise NotImplementedError(
                "A static normal phase with a spring needs shear_spring_rigid_face=true "
                "(or a locked shear edge)."
            )
    d = 3
    moving, stationary = model["moving"], model["stationary"]
    offset = d * moving.n_nodes
    total = offset + d * stationary.n_nodes
    stiffness = sps.block_diag(
        [_block_stiffness(moving, model["moving_material"], d),
         _block_stiffness(stationary, model["stationary_material"], d)],
        format="csr",
    )
    master = np.asarray(model["master_nodes"], dtype=np.int64)
    slave = np.asarray(model["slave_nodes"], dtype=np.int64)
    n = master.size
    weights = np.asarray(model["interface_weights"], dtype=np.float64)
    kn = float(model["penalty_n"])
    kt = np.broadcast_to(np.asarray(model["penalty_t"], dtype=np.float64), (n,))
    healing = float(model.get("healing_fraction", 1.0))
    mu_k = np.asarray(model["mu_k_profile"], dtype=np.float64)
    mu_s = mu_k + healing * (np.asarray(model["mu_s_profile"], dtype=np.float64) - mu_k)
    mx, sx = d * master, offset + d * slave
    mt = [d * master + 1, d * master + 2]            # tangential y, z
    st = [offset + d * slave + 1, offset + d * slave + 2]
    force = np.asarray(model["force_normal"], dtype=np.float64)
    gap = np.asarray(model["interface_initial_gap"], dtype=np.float64)
    stuck_offset = (np.zeros((n, 2)) if plastic_slip is None
                    else np.asarray(plastic_slip, dtype=np.float64).reshape(n, 2))

    fixed = set(np.asarray(model["fixed_dofs"], dtype=np.int64).tolist())
    face = np.asarray(model["moving_shear_loading_dofs"], dtype=np.int64)
    rigid_face = (model["shear_loading_mode"] == "spring-displacement"
                  and model["shear_spring_rigid_face"] and not config.lock_shear_edge_during_normal)
    if config.lock_shear_edge_during_normal:
        fixed.update(np.asarray(model["moving_shear_edge_dofs"], dtype=np.int64).tolist())
    free = np.setdiff1d(np.arange(total), np.fromiter(fixed, dtype=np.int64))
    column = np.full(total, -1, dtype=np.int64)
    column[free] = np.arange(free.size)
    if rigid_face:
        column[face] = column[face[0]]
        used = np.unique(column[column >= 0])
        remap = np.full(column.max() + 1, -1, dtype=np.int64)
        remap[used] = np.arange(used.size)
        column[column >= 0] = remap[column[column >= 0]]
    n_reduced = int(column.max()) + 1
    rows = np.flatnonzero(column >= 0)
    transform = sps.csr_matrix((np.ones(rows.size), (rows, column[rows])), shape=(total, n_reduced))
    reduced_elastic = (transform.T @ stiffness @ transform).tocsr()
    spring = 0.0
    if rigid_face:
        spring = float(model["shear_loading_stiffness"]) * float(np.sum(model["force_shear_unit"]))
    in_contact = gap <= 0.0
    sliding = np.zeros(n, dtype=bool)
    direction = np.zeros((n, 2))
    history = []
    for iteration in range(1, max_iterations + 1):
        r, c, v = [], [], []
        def add(rows_, cols_, vals):
            r.append(rows_); c.append(cols_); v.append(vals)
        normal = weights * kn * in_contact
        for a, b, sgn in ((mx, mx, 1), (mx, sx, -1), (sx, mx, -1), (sx, sx, 1)):
            add(a, b, sgn * normal)
        stick = in_contact & ~sliding
        tangential = weights * kt * stick
        slide = [weights * mu_s * kn * direction[:, j] * (in_contact & sliding) for j in range(2)]
        for j in range(2):
            for a, b, sgn in ((mt[j], mt[j], 1), (mt[j], st[j], -1), (st[j], mt[j], -1), (st[j], st[j], 1)):
                add(a, b, sgn * tangential)
            for a, b, sgn in ((mt[j], mx, 1), (mt[j], sx, -1), (st[j], mx, -1), (st[j], sx, 1)):
                add(a, b, sgn * slide[j])
        contact = sps.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))),
                                 shape=(total, total))
        matrix = (reduced_elastic + transform.T @ contact @ transform).tocsc()
        if rigid_face:
            platen = int(column[face[0]])
            matrix = matrix + sps.csc_matrix(([spring], ([platen], [platen])), shape=matrix.shape)
        rhs = force.copy()
        if rigid_face and actuator_displacement:
            rhs[face] += spring * actuator_displacement / face.size
        np.add.at(rhs, mx, normal * gap)
        np.add.at(rhs, sx, -normal * gap)
        for j in range(2):
            np.add.at(rhs, mt[j], slide[j] * gap)
            np.add.at(rhs, st[j], -slide[j] * gap)
            np.add.at(rhs, mt[j], tangential * stuck_offset[:, j])
            np.add.at(rhs, st[j], -tangential * stuck_offset[:, j])
        q = _linear_solve(matrix, transform.T @ rhs)
        u = transform @ q
        overlap = u[mx] - u[sx] - gap
        tangent = np.stack([u[mt[j]] - u[st[j]] for j in range(2)], axis=1)
        sigma = kn * overlap
        trial = kt[:, None] * (tangent - stuck_offset)
        trial_norm = np.linalg.norm(trial, axis=1)
        new_contact = overlap > 0.0
        new_sliding = new_contact & (trial_norm > mu_s * sigma)
        new_direction = np.where(new_sliding[:, None],
                                 trial / np.where(trial_norm > 0.0, trial_norm, 1.0)[:, None], 0.0)
        history.append({"iteration": iteration, "open": int((~new_contact).sum()),
                        "sliding": int(new_sliding.sum())})
        if (np.array_equal(new_contact, in_contact) and np.array_equal(new_sliding, sliding)
                and np.allclose(new_direction, direction, rtol=0.0, atol=1e-10)):
            break
        in_contact, sliding, direction = new_contact, new_sliding, new_direction
    else:
        raise RuntimeError(f"Static normal phase did not converge in {max_iterations} iterations: {history[-3:]}")

    sigma = np.where(in_contact, sigma, 0.0)
    tau = np.where(sliding[:, None], direction * (mu_s * sigma)[:, None],
                   kt[:, None] * (tangent - stuck_offset)) * in_contact[:, None]
    plastic = np.where(sliding[:, None], tangent - tau / kt[:, None], stuck_offset)
    residual = stiffness @ u + contact @ u - rhs
    if rigid_face:
        residual[face] += spring * u[face[0]] / face.size
    free_residual = transform.T @ residual
    tau_norm = np.linalg.norm(tau, axis=1)
    ratio = np.where(sigma > 0.0, tau_norm / np.where(sigma > 0.0, sigma, 1.0), 0.0)
    return {
        "u": u,
        "plastic_slip": plastic,
        "cumulative_slip": np.linalg.norm(plastic, axis=1),
        "sigma_n": sigma,
        "tau": tau,
        "tau_over_sigma": ratio,
        "sliding_nodes": int(sliding.sum()),
        "open_nodes": int((~in_contact).sum()),
        "iterations": len(history),
        "relative_residual": float(np.linalg.norm(free_residual) / max(np.linalg.norm(transform.T @ force), 1e-30)),
        "loading_face_displacement": float(np.mean(u[face])),
    }
