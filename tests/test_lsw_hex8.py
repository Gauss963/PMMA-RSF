"""Hexahedral 3-D LSW model: mesh, supports, and agreement with the 2-D model in the
plane-strain limit."""
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tatva.pmma.dynamics import build_case_model, create_structured_hex_block  # noqa: E402
from tatva.pmma.lsw import load_lsw_case  # noqa: E402
from tatva.pmma.model import BlockSpec  # noqa: E402

SOURCE = Path(__file__).resolve().parents[1] / "cases/lsw_q4_h2_fillet10lead_gap7_mus030_muk003.toml"


def _coarse(cfg, **changes):
    settings = dict(mesh_size=20.0, fault_end_refinement_size=None, dtype="float64",
                    normal_phase_time=1e-6, shear_phase_time=1e-6, shear_ramp_time=1e-6)
    settings.update(changes)
    return replace(cfg, **settings)


def test_hex_block_extrudes_quad_mesh():
    spec = BlockSpec("moving-block", (0.0, 0.0), (40.0, 100.0), 1)
    mesh, nodes, faces, plot, parents = create_structured_hex_block(
        spec, 10.0, 30.0, np.float64, thickness_mesh_size=10.0)
    n2 = 5 * 11
    assert mesh.coords.shape == (n2 * 5, 3)                 # 3 -> 4 layers (even)
    assert mesh.elements.shape == (4 * 10 * 4, 8)
    z = np.unique(np.asarray(mesh.coords)[:, 2])
    assert np.isclose(z, 15.0).any()                        # node row on the mid-plane
    assert np.asarray(faces["moving-block-front"]).shape[1] == 4
    assert set(np.asarray(nodes["moving-block-bottom"]).tolist()) == set(range(n2))
    assert plot.shape == (40, 4) and parents.shape == (40,)


def test_hex_masses_and_fault_weights_scale_with_thickness():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg2 = _coarse(cfg)
    cfg3 = replace(cfg2, element_type="hex8", dimension=3, thickness=50.0,
                   thickness_mesh_size=25.0, thickness_boundary="plane-strain")
    m2, m3 = build_case_model(case, cfg2), build_case_model(case, cfg3)
    assert np.isclose(np.sum(m3["mass_flat"]) / 3, 50.0 * np.sum(m2["mass_flat"]) / 2, rtol=1e-12)
    assert np.isclose(np.sum(m3["interface_weights"]), 50.0 * np.sum(m2["interface_weights"]),
                      rtol=1e-12)
    assert np.isclose(np.sum(m3["force_normal"]), 50.0 * np.sum(m2["force_normal"]), rtol=1e-12)
    # plane strain: u_z fixed on every node of both blocks
    z_dofs = np.arange(2, m3["mass_flat"].size, 3)
    assert np.isin(z_dofs, np.asarray(m3["fixed_dofs"])).all()


def test_free_faces_hold_only_the_mid_plane_lines():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg3 = replace(_coarse(cfg), element_type="hex8", dimension=3, thickness=50.0,
                   thickness_mesh_size=12.5, thickness_boundary="free")
    model = build_case_model(case, cfg3)
    fixed = np.asarray(model["fixed_dofs"])
    z_fixed = fixed[fixed % 3 == 2]
    n_moving = model["moving"].n_nodes
    coords = np.concatenate([np.asarray(model["moving"].mesh.coords),
                             np.asarray(model["stationary"].mesh.coords)])
    nodes = np.where(z_fixed < 3 * n_moving, z_fixed // 3, n_moving + (z_fixed - 3 * n_moving) // 3)
    assert z_fixed.size > 0 and np.allclose(coords[nodes, 2], 25.0)


def test_hex8_rejects_rate_state_and_2d():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="dimension=3"):
        build_case_model(case, replace(_coarse(cfg), element_type="hex8"))
    with pytest.raises(ValueError, match="slip-weakening"):
        build_case_model(case, replace(_coarse(cfg), element_type="hex8", dimension=3,
                                       thickness=50.0, friction_law="rate-state-vws"))
