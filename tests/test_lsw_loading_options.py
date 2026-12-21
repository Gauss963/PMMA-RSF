from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sps

from tatva.pmma.dynamics import build_case_model, run_simulation_dumped
from tatva.pmma.lsw import load_lsw_case


SOURCE = Path(__file__).resolve().parents[1] / "cases/lsw_uniform_q4_normal_stress_16mpa.toml"


def _short(cfg, **changes):
    """Coarse mesh and phases short enough for a unit test, at the production dt."""
    settings = dict(mesh_size=20, normal_phase_time=2e-5, normal_ramp_time=1e-5,
                    shear_phase_time=4e-5, shear_ramp_time=2e-5, stop_shear_loading_on_rupture=False)
    settings.update(changes)
    return replace(cfg, **settings)


def test_uniform_cases_drop_nucleation_zone_and_creep():
    for name in ("lsw_uniform_q4_normal_stress_16mpa.toml",
                 "lsw_uniform_q4_chamfer20x5_normal_stress_16mpa.toml"):
        _, cfg, _, _ = load_lsw_case(SOURCE.parent / name)
        assert cfg.element_type == "quad4"
        assert cfg.loading_edge_nucleation_length == 0.0
        assert cfg.leading_edge_creep_length == 0.0
        assert cfg.leading_edge_creep_relaxation_time == 0.0
        assert cfg.shear_post_ramp_rate == 0.0


def test_post_ramp_rate_continues_actuator_after_ramp():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _short(cfg, shear_post_ramp_rate=5.0)
    model = build_case_model(case, cfg)
    dt = float(model["dt"])
    schedule = np.asarray(model["shear_displacement_shear"], dtype=np.float64)
    ramp_steps = int(np.ceil(cfg.shear_ramp_time / dt))
    target = cfg.shear_displacement_s_override
    assert schedule[ramp_steps - 1] == pytest.approx(target, rel=1e-6)
    after = np.arange(1, schedule.size - ramp_steps + 1) * dt
    np.testing.assert_allclose(schedule[ramp_steps:], target + 5.0 * after, rtol=1e-6)
    velocity = np.asarray(model["shear_velocity_shear"], dtype=np.float64)
    np.testing.assert_allclose(velocity[ramp_steps + 1:], 5.0, rtol=1e-3)


def test_post_ramp_rate_rejects_negative_or_stress_loading():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="non-negative"):
        build_case_model(case, _short(cfg, shear_post_ramp_rate=-1.0))
    with pytest.raises(ValueError, match="displacement"):
        build_case_model(case, _short(cfg, shear_post_ramp_rate=1.0, shear_loading_mode="stress"))


def test_spring_reaction_reports_spring_force(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _short(cfg, shear_loading_mode="spring-displacement", shear_loading_stiffness=25.0,
                 lock_shear_edge_during_normal=False)
    result = run_simulation_dumped(case, cfg, tmp_path / "spring.h5", frames_per_phase=4,
                                   shear_frames_per_phase=8, include_initial_frame=False)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    traction = history[:, columns.index("applied_shear")]
    reaction = history[:, columns.index("shear_boundary_reaction")]
    actuator = history[:, columns.index("applied_shear_displacement")]
    face = history[:, columns.index("loading_face_displacement")]
    # Spring force per unit thickness = k (actuator - face) x 200 mm loaded face.
    np.testing.assert_allclose(reaction, traction * 200.0, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(traction, 25.0 * (actuator - face), rtol=1e-4, atol=1e-6)
    assert np.any(np.abs(reaction) > 1.0)


def test_rigid_spring_face_moves_as_one_body(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _short(cfg, shear_loading_mode="spring-displacement", shear_loading_stiffness=25.0,
                 shear_spring_rigid_face=True, lock_shear_edge_during_normal=False)
    result = run_simulation_dumped(case, cfg, tmp_path / "rigid.h5", frames_per_phase=4,
                                   shear_frames_per_phase=8, include_initial_frame=False)
    with h5py.File(tmp_path / "rigid.h5") as h5:
        assert h5.attrs["shear_spring_rigid_face"] == 1
        coords = h5["moving/coords"][:]
        face_uy = h5["moving/displacement"][:, coords[:, 1] < 1e-9, 1]
    assert face_uy.shape[1] > 2 and np.abs(face_uy).max() > 0.0
    np.testing.assert_array_equal(np.ptp(face_uy, axis=1), 0.0)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    np.testing.assert_allclose(history[:, columns.index("loading_face_displacement")],
                               face_uy[:, 0], rtol=1e-5, atol=1e-9)


def test_rigid_spring_face_requires_spring_loading():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="spring-displacement"):
        build_case_model(case, _short(cfg, shear_spring_rigid_face=True))


def test_reset_slip_weakening_at_shear_start_clears_normal_phase_slip(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    # Low friction so the contact ends slip during the (short, fast) normal ramp.
    case = replace(case, friction=replace(case.friction, mu_s=0.1, mu_k=0.05))
    cfg = _short(cfg, reset_slip_weakening_at_shear_start=True)
    run_simulation_dumped(case, cfg, tmp_path / "reset.h5", frames_per_phase=4,
                          shear_frames_per_phase=8, include_initial_frame=False)
    with h5py.File(tmp_path / "reset.h5") as h5:
        phase = h5["phase_id"][:]
        slip = h5["interface/cumulative_slip"][:]
        erased = h5.attrs["slip_weakening_reset_max_cumulative_slip"]
        assert h5.attrs["reset_slip_weakening_at_shear_start"] == 1
    last_normal = np.flatnonzero(phase == 1)[-1]
    assert erased > 0.0
    assert slip[last_normal].max() == pytest.approx(erased, rel=1e-6)
    # The first shear frame only holds slip accumulated after the reset.
    assert slip[last_normal + 1].max() < slip[last_normal].max()


def test_reset_slip_weakening_requires_slip_weakening_law():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="slip-weakening"):
        build_case_model(case, _short(cfg, reset_slip_weakening_at_shear_start=True,
                                      friction_law="rate-state-regularized"))


def _static_spring_cfg(cfg, **changes):
    return _short(cfg, shear_loading_mode="spring-displacement", shear_loading_stiffness=25.0,
                  shear_spring_rigid_face=True, lock_shear_edge_during_normal=False,
                  reset_slip_weakening_at_shear_start=True, normal_phase_mode="static",
                  normal_ramp_time=0.0, **changes)


def test_static_normal_solution_is_an_equilibrium():
    from tatva.pmma.static_normal import solve_static_normal_phase

    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _static_spring_cfg(cfg)
    model = build_case_model(case, cfg)
    state = solve_static_normal_phase(model, cfg)
    assert state["relative_residual"] < 1e-9
    assert state["open_nodes"] == 0
    weights = np.asarray(model["interface_weights"], dtype=np.float64)
    # Moving-block x equilibrium: contact normal force balances the applied 16 MPa x 500 mm.
    assert np.sum(weights * state["sigma_n"]) == pytest.approx(16.0 * 500.0, rel=1e-6)
    assert np.all(state["tau_over_sigma"] <= np.asarray(model["mu_s_profile"]) + 1e-9)


def test_static_normal_start_holds_still(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    case = replace(case, friction=replace(case.friction, mu_s=0.25, mu_k=0.15))
    cfg = _static_spring_cfg(cfg)
    result = run_simulation_dumped(case, cfg, tmp_path / "static.h5", frames_per_phase=8,
                                   shear_frames_per_phase=4, include_initial_frame=True)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    with h5py.File(tmp_path / "static.h5") as h5:
        phase = h5["phase_id"][:]
        elastic = h5.attrs["static_normal_relative_residual"]
        assert h5.attrs["normal_phase_mode"] == "static"
    assert elastic < 1e-9
    normal = phase == 1
    kinetic = history[normal, columns.index("kinetic_energy")]
    stored = history[normal, columns.index("elastic_energy")]
    assert kinetic.max() < 1e-4 * stored.max()


def test_static_normal_requires_zero_ramp_and_shear_only_weakening():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="normal_ramp_time"):
        build_case_model(case, _short(cfg, normal_phase_mode="static", normal_ramp_time=1e-5,
                                      reset_slip_weakening_at_shear_start=True))
    with pytest.raises(ValueError, match="reset_slip_weakening_at_shear_start"):
        build_case_model(case, _short(cfg, normal_phase_mode="static", normal_ramp_time=0.0))


def test_float64_requires_x64_instead_of_silently_truncating():
    import jax

    case, cfg, _, _ = load_lsw_case(SOURCE)
    if jax.config.read("jax_enable_x64"):
        pytest.skip("x64 already enabled in this process")
    with pytest.raises(ValueError, match="x64"):
        build_case_model(case, _short(cfg, dtype="float64"))


def _fillet_model(cfg, case, *, radius=10.0, fine=None, mesh=5.0):
    return build_case_model(case, replace(
        cfg, mesh_size=mesh, time_step_override=None, fault_end_refinement_size=fine,
        moving_leading_fault_fillet_radius=radius, moving_loading_fault_fillet_radius=radius))


def test_fault_corner_fillets_follow_quarter_circles_and_start_with_a_gap():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    model = _fillet_model(cfg, case, radius=10.0)
    coords = np.asarray(model["moving"].mesh.coords, dtype=np.float64)
    front = np.asarray(model["moving"].boundary_nodes["moving-block-front"])
    y, x = coords[front, 1], coords[front, 0]
    recess = np.zeros_like(y)
    d_lead = np.clip(y - 490.0, 0.0, 10.0); d_load = np.clip(10.0 - y, 0.0, 10.0)
    recess += 10.0 - np.sqrt(100.0 - d_lead**2) + 10.0 - np.sqrt(100.0 - d_load**2)
    np.testing.assert_allclose(x, 200.0 - recess, atol=1e-4)
    # Every front node is paired; the gap equals the recess and is zero off the fillets.
    gap = np.asarray(model["interface_initial_gap"], dtype=np.float64)
    master = np.asarray(model["master_nodes"])
    assert master.size == front.size
    paired_y = coords[master, 1]
    expected = np.interp(paired_y, np.sort(y), (200.0 - x)[np.argsort(y)])
    np.testing.assert_allclose(gap, expected, atol=1e-4)
    assert np.all(gap[(paired_y > 10.0) & (paired_y < 490.0)] == 0.0)
    assert gap.max() == pytest.approx(10.0, abs=1e-4)


def test_flat_fault_has_zero_initial_gap():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    model = build_case_model(case, _short(cfg))
    assert np.all(np.asarray(model["interface_initial_gap"]) == 0.0)


def test_fault_end_refinement_matches_nodes_across_the_fault():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    coarse = _fillet_model(cfg, case, radius=0.0, fine=None)
    model = _fillet_model(cfg, case, radius=0.0, fine=0.5)
    moving_y = np.unique(np.asarray(model["moving"].mesh.coords)[:, 1])
    stationary_y = np.unique(np.asarray(model["stationary"].mesh.coords)[:, 1])
    on_fault = stationary_y[stationary_y <= 500.0 + 1e-9]
    np.testing.assert_array_equal(moving_y, on_fault)
    spacing = np.diff(moving_y)
    assert spacing.min() == pytest.approx(0.5, rel=1e-6)
    assert spacing.max() <= 5.0 + 1e-9
    assert spacing[0] == pytest.approx(0.5, rel=1e-6) and spacing[-1] == pytest.approx(0.5, rel=1e-6)
    x = np.unique(np.asarray(model["moving"].mesh.coords)[:, 0])
    assert np.diff(x)[-1] == pytest.approx(0.5, rel=1e-6)
    front = np.asarray(model["moving"].boundary_nodes["moving-block-front"])
    assert np.asarray(model["master_nodes"]).size == front.size
    assert len(model["moving"].mesh.elements) > len(coarse["moving"].mesh.elements)


def test_static_normal_with_fillets_opens_the_recessed_pairs():
    from tatva.pmma.static_normal import solve_static_normal_phase

    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _static_spring_cfg(cfg, mesh_size=5.0, time_step_override=None, fault_end_refinement_size=1.0,
                             moving_leading_fault_fillet_radius=10.0, moving_loading_fault_fillet_radius=10.0)
    model = build_case_model(case, cfg)
    state = solve_static_normal_phase(model, cfg)
    assert state["relative_residual"] < 1e-9
    weights = np.asarray(model["interface_weights"], dtype=np.float64)
    assert np.sum(weights * state["sigma_n"]) == pytest.approx(16.0 * 500.0, rel=1e-6)
    gap = np.asarray(model["interface_initial_gap"], dtype=np.float64)
    assert state["open_nodes"] > 0
    assert np.all(state["sigma_n"][gap > 1.0] == 0.0)


def test_filleted_refined_dynamics_holds_static_start(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _static_spring_cfg(cfg, mesh_size=20.0, time_step_override=None, fault_end_refinement_size=5.0,
                             moving_leading_fault_fillet_radius=10.0, moving_loading_fault_fillet_radius=10.0)
    result = run_simulation_dumped(case, cfg, tmp_path / "fillet.h5", frames_per_phase=4,
                                   shear_frames_per_phase=4, include_initial_frame=True)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    assert np.all(np.isfinite(history))
    with h5py.File(tmp_path / "fillet.h5") as h5:
        assert h5.attrs["moving_leading_fault_fillet_radius"] == 10.0
        assert h5.attrs["fault_end_refinement_size"] == 5.0
        normal = h5["phase_id"][:] == 1
    kinetic = history[normal, columns.index("kinetic_energy")]
    assert kinetic.max() < 1e-4 * history[normal, columns.index("elastic_energy")].max()


def test_short_fault_cuts_leave_only_the_middle_in_contact():
    from tatva.pmma.static_normal import solve_static_normal_phase

    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _static_spring_cfg(cfg, mesh_size=5.0, time_step_override=None, fault_end_refinement_size=1.0,
                             moving_leading_chamfer_along_fault=0.0, moving_leading_chamfer_perpendicular=0.0,
                             moving_leading_fault_fillet_radius=0.0, moving_loading_fault_fillet_radius=0.0,
                             moving_fault_cut_along=100.0, moving_fault_cut_depth=20.0)
    model = build_case_model(case, cfg)
    coords = np.asarray(model["moving"].mesh.coords, dtype=np.float64)
    # The cut faces are straight: 20 mm deep at the end faces, zero at y = 100 and 400.
    right_edge = {y: coords[coords[:, 1] == y, 0].max() for y in np.unique(coords[:, 1])}
    y = np.array(sorted(right_edge)); x = np.array([right_edge[v] for v in y])
    np.testing.assert_allclose(x, 200.0 - 20.0 * np.clip(np.maximum(100.0 - y, y - 400.0) / 100.0, 0, 1),
                               atol=1e-4)
    master = np.asarray(model["master_nodes"])
    assert coords[master, 1].min() == 100.0 and coords[master, 1].max() == 400.0
    assert np.all(np.asarray(model["interface_initial_gap"]) == 0.0)
    weights = np.asarray(model["interface_weights"], dtype=np.float64)
    assert weights.sum() == pytest.approx(300.0, rel=1e-6)
    assert np.diff(np.sort(coords[master, 1])).min() == pytest.approx(1.0, rel=1e-6)
    # The whole normal load on the 500 mm back passes through the 300 mm fault.
    state = solve_static_normal_phase(model, cfg)
    assert state["relative_residual"] < 1e-9
    assert np.sum(weights * state["sigma_n"]) == pytest.approx(16.0 * 500.0, rel=1e-6)


def test_restart_continues_from_previous_final_state(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    first_cfg = _static_spring_cfg(cfg, shear_displacement_s_override=0.05)
    first = tmp_path / "first.h5"
    run_simulation_dumped(case, first_cfg, first, frames_per_phase=4, shear_frames_per_phase=4,
                          include_initial_frame=True)
    with h5py.File(first) as h5:
        final = h5["final_state"]
        actuator = float(final.attrs["applied_shear_displacement"])
        plastic = np.asarray(final["plastic_slip"])
        assert final["u"].shape[0] == int(h5["moving/displacement"].shape[1] * 2
                                         + h5["stationary/displacement"].shape[1] * 2)
    assert actuator == pytest.approx(0.05, rel=1e-6)

    second_cfg = _static_spring_cfg(cfg, shear_displacement_s_override=0.0, shear_ramp_time=0.0,
                                    shear_post_ramp_rate=10.0, restart_from_file=str(first))
    model = build_case_model(case, second_cfg)
    schedule = np.asarray(model["shear_displacement_shear"], dtype=np.float64)
    dt = float(model["dt"])
    np.testing.assert_allclose(schedule, actuator + 10.0 * dt * np.arange(1, schedule.size + 1), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(model["shear_displacement_pressure"]), actuator, rtol=1e-6)
    second = tmp_path / "second.h5"
    result = run_simulation_dumped(case, second_cfg, second, frames_per_phase=4,
                                   shear_frames_per_phase=4, include_initial_frame=True)
    with h5py.File(second) as h5:
        assert h5.attrs["restart_actuator_displacement"] == pytest.approx(actuator)
        normal = h5["phase_id"][:] == 1
        start_plastic = h5["interface/plastic_slip"][0]
    # Stuck pairs keep the earlier plastic offset (none slide at mu_s on this short case);
    # on this coarse mesh every pair is also a plotted interface node.
    assert start_plastic.size == plastic.size
    np.testing.assert_allclose(start_plastic, plastic, atol=1e-9)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    kinetic = history[normal, columns.index("kinetic_energy")]
    assert kinetic.max() < 1e-4 * history[normal, columns.index("elastic_energy")].max()


def test_restart_requires_static_spring_start(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="restart_from_file"):
        build_case_model(case, _short(cfg, restart_from_file=str(tmp_path / "missing.h5")))


def test_shear_loading_face_gap_leaves_a_free_strip_at_the_fault():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    full = build_case_model(case, _short(cfg, mesh_size=5.0))
    gapped = build_case_model(case, _short(cfg, mesh_size=5.0, shear_loading_face_gap=5.0))
    coords = np.asarray(gapped["moving"].mesh.coords)
    loaded = np.asarray(gapped["moving_shear_loading_dofs"]) // 2
    assert coords[loaded, 0].max() == pytest.approx(195.0)
    assert np.all(coords[loaded, 1] == 0.0)
    assert np.asarray(gapped["moving_shear_edge_dofs"]).size == loaded.size
    assert float(np.sum(gapped["force_shear_unit"])) == pytest.approx(195.0)
    assert float(np.sum(full["force_shear_unit"])) == pytest.approx(200.0)
    assert gapped["shear_loading_face_width"] == pytest.approx(195.0)
    corner = np.flatnonzero((coords[:, 0] == 200.0) & (coords[:, 1] == 0.0))
    assert np.asarray(gapped["force_shear_unit"])[2 * corner + 1] == 0.0


def test_contact_time_step_is_per_pair_only_on_refined_meshes():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    uniform = build_case_model(case, _short(cfg, mesh_size=5.0, time_step_override=None))
    masses = np.asarray(uniform["mass_flat"], dtype=np.float64)
    fixed = np.asarray(uniform["fixed_dofs"])
    free = np.setdiff1d(np.arange(masses.size), fixed)
    weights = np.asarray(uniform["interface_weights"], dtype=np.float64)
    global_bound = 0.25 * np.sqrt(masses[free].min() / float(uniform["penalty_n"]) / weights.max())
    assert float(uniform["dt_contact"]) == pytest.approx(global_bound, rel=1e-6)

    refined = build_case_model(case, _short(cfg, mesh_size=5.0, time_step_override=None,
                                            fault_end_refinement_size=0.5))
    masses = np.asarray(refined["mass_flat"], dtype=np.float64)
    master = np.asarray(refined["master_nodes"]); slave = np.asarray(refined["slave_nodes"])
    offset = int(refined["moving_offset"])
    pair_mass = np.minimum(masses[2 * master], masses[offset + 2 * slave])
    weights = np.asarray(refined["interface_weights"], dtype=np.float64)
    per_pair = 0.25 * np.sqrt(np.min(pair_mass / (2.0 * float(refined["penalty_n"]) * weights)))
    assert float(refined["dt_contact"]) == pytest.approx(per_pair, rel=1e-6)
    free = np.setdiff1d(np.arange(masses.size), np.asarray(refined["fixed_dofs"]))
    assert per_pair > 0.25 * np.sqrt(masses[free].min() / float(refined["penalty_n"]) / weights.max())


def test_partial_healing_sets_strength_and_remaining_weakening(tmp_path):
    from tatva.pmma.static_normal import solve_static_normal_phase

    case, cfg, _, _ = load_lsw_case(SOURCE)
    case = replace(case, friction=replace(case.friction, mu_s=0.25, mu_k=0.15))
    cfg = _static_spring_cfg(cfg, healing_fraction=0.5, shear_displacement_s_override=0.0)
    model = build_case_model(case, cfg)
    state = solve_static_normal_phase(model, cfg)
    assert state["tau_over_sigma"].max() == pytest.approx(0.20, abs=1e-6)  # ends slide at the healed strength
    run_simulation_dumped(case, cfg, tmp_path / "heal.h5", frames_per_phase=4,
                          shear_frames_per_phase=4, include_initial_frame=True)
    with h5py.File(tmp_path / "heal.h5") as h5:
        assert h5.attrs["healing_fraction"] == 0.5
        first_shear = int(np.flatnonzero(h5["phase_id"][:] == 2)[0])
        mu = h5["interface/friction_coefficient"][first_shear]
        dc = h5["interface/critical_slip_profile"][:]
        memory = h5["interface/cumulative_slip"][first_shear]
    np.testing.assert_allclose(mu, 0.20, atol=1e-6)
    np.testing.assert_allclose(memory, 0.5 * dc, rtol=1e-5)


def test_healing_fraction_validation():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    with pytest.raises(ValueError, match="healing_fraction"):
        build_case_model(case, _short(cfg, healing_fraction=0.0, reset_slip_weakening_at_shear_start=True))
    with pytest.raises(ValueError, match="reset_slip_weakening_at_shear_start"):
        build_case_model(case, _short(cfg, healing_fraction=0.5))


def test_platen_spring_pushes_but_never_pulls(tmp_path):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    # Retract the actuator well past the face: the platen must lift off, not pull.
    cfg = _static_spring_cfg(cfg, shear_displacement_s_override=-0.5)
    result = run_simulation_dumped(case, cfg, tmp_path / "liftoff.h5", frames_per_phase=4,
                                   shear_frames_per_phase=16, include_initial_frame=True)
    columns = list(result["columns"])
    history = np.asarray(result["history"], dtype=np.float64)
    force = history[:, columns.index("shear_boundary_reaction")]
    with h5py.File(tmp_path / "liftoff.h5") as h5:
        last_normal = int(np.flatnonzero(h5["phase_id"][:] == 1)[-1])
    assert force.min() >= 0.0
    assert force[last_normal] > 0.0 and force[-1] == 0.0  # pushing after normal load, lifted off at the end


def test_benchmark_mode_runs_cases_without_a_timestep_override(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/run_lsw_case.py"),
         str(root / "cases/lsw_q4_h05_chamfer_gap7_mus030_muk030.toml"),
         "--benchmark-steps", "10", "--mesh-size", "8", "--run-dir", str(tmp_path / "run")],
        capture_output=True, text=True, cwd=root)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "run/data/simulation.h5").exists()


def test_static_sliding_coupling_low_rank_solve_matches_full_matrix():
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    from tatva.pmma.static_normal import _linear_solve, _woodbury_solve

    rng = np.random.default_rng(0)
    half = sps.random(60, 60, density=0.1, random_state=1)
    matrix = sps.csc_matrix(half @ half.T + sps.eye(60))
    rows = sps.csc_matrix(rng.normal(size=(60, 3)))
    columns = sps.csc_matrix(rng.normal(size=(60, 3)))
    rhs = rng.normal(size=60)
    expected = np.linalg.solve((matrix + rows @ columns.T).toarray(), rhs)
    solve = spla.factorized(matrix)
    assert _linear_solve(matrix, rhs, rows, columns) == pytest.approx(expected, rel=1e-9)
    assert _woodbury_solve(solve, rhs, rows, columns) == pytest.approx(expected, rel=1e-9)
    assert _woodbury_solve(solve, rhs, rows[:, :0], columns[:, :0]) == pytest.approx(solve(rhs))


def test_irregular_chunks_use_few_programs():
    from tatva.pmma.dynamics import chunk_pieces, regular_chunk_lengths

    regular = regular_chunk_lengths([444] * 50 + [443] * 30 + [17, 426, 200, 244])
    assert regular == {443, 444}
    lengths = range(1, 600)
    assert all(sum(chunk_pieces(n, regular)) == n for n in lengths)
    assert {size for n in lengths for size in chunk_pieces(n, regular)} == {1, 4, 16, 64, 256, 443, 444}


def test_chunk_splitting_does_not_change_the_result(tmp_path, monkeypatch):
    from tatva.pmma import dynamics

    case, cfg, _, _ = load_lsw_case(SOURCE)
    cfg = _static_spring_cfg(cfg)
    frames = dict(frames_per_phase=5, shear_frames_per_phase=7, interface_frames_per_phase=11,
                  shear_interface_frames_per_phase=17)
    split = run_simulation_dumped(case, cfg, tmp_path / "split.h5", **frames)
    monkeypatch.setattr(dynamics, "chunk_pieces", lambda length, regular: [length])
    whole = run_simulation_dumped(case, cfg, tmp_path / "whole.h5", **frames)
    np.testing.assert_allclose(split["history"], whole["history"], rtol=1e-12, atol=1e-14)
    with h5py.File(tmp_path / "split.h5") as a, h5py.File(tmp_path / "whole.h5") as b:
        assert a.attrs["saved_interface_frames"] == b.attrs["saved_interface_frames"]
        for name in a["final_state"]:
            scale = np.abs(b["final_state"][name][:]).max()
            np.testing.assert_allclose(a["final_state"][name][:], b["final_state"][name][:],
                                       atol=1e-10 * scale, rtol=0)


def test_static_normal_cholmod_matches_superlu(monkeypatch):
    pytest.importorskip("sksparse.cholmod")
    from tatva.pmma.static_normal import solve_static_normal_phase

    case, cfg, _, _ = load_lsw_case(SOURCE)
    case = replace(case, friction=replace(case.friction, mu_s=0.12, mu_k=0.1))
    cfg = _static_spring_cfg(cfg)
    model = build_case_model(case, cfg)
    expected = solve_static_normal_phase(model, cfg)
    assert expected["sliding_nodes"] > 0  # exercises the low-rank sliding term
    monkeypatch.setenv("PMMA_STATIC_LINEAR_SOLVER", "cholmod")
    state = solve_static_normal_phase(model, cfg)
    assert state["sliding_nodes"] == expected["sliding_nodes"]
    assert state["relative_residual"] < 1e-9
    np.testing.assert_allclose(state["u"], expected["u"], rtol=0, atol=1e-9 * np.abs(expected["u"]).max())


def _damped_cfg(cfg, beta, **changes):
    return _static_spring_cfg(cfg, stiffness_damping_time=beta, **changes)


def test_stiffness_damping_defaults_off_and_is_validated():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    assert cfg.stiffness_damping_time == 0.0
    for bad in (-1e-9, float("nan")):
        with pytest.raises(ValueError, match="stiffness_damping_time"):
            build_case_model(case, _damped_cfg(cfg, bad))
    undamped = build_case_model(case, _damped_cfg(cfg, 0.0, time_step_override=None, contact_safety_factor=2.0))
    # beta far above the element period: the bulk limit shrinks instead of the run blowing up.
    strong = build_case_model(case, _damped_cfg(cfg, 1e-4, time_step_override=None, contact_safety_factor=2.0))
    assert strong["dt"] < 0.2 * undamped["dt"]


def _reference_run(model, cfg, beta, normal=0.0, tangential=0.0):
    """Central difference of M a = f - K (u + beta v) - Z v - contact with a stuck, closed fault,
    from the assembled stiffness: shares no force or damping code with the simulation."""
    from tatva.pmma.static_normal import _block_stiffness, solve_static_normal_phase

    k = sps.block_diag([_block_stiffness(model["moving"], model["moving_material"]),
                        _block_stiffness(model["stationary"], model["stationary_material"])]).tocsr()
    m, dt = np.asarray(model["mass_flat"]), float(model["dt"])
    offset = 2 * model["moving"].n_nodes
    a, b = 2 * np.asarray(model["master_nodes"]), offset + 2 * np.asarray(model["slave_nodes"])
    w, kn = np.asarray(model["interface_weights"]), float(model["penalty_n"])
    kt = np.asarray(model["penalty_t"])
    face, fixed = np.asarray(model["moving_shear_loading_dofs"]), np.asarray(model["fixed_dofs"])
    unit, spring = np.asarray(model["force_shear_unit"]), float(model["shear_loading_stiffness"])
    state = solve_static_normal_phase(model, cfg)
    assert state["sliding_nodes"] == 0 and state["open_nodes"] == 0
    material = model["moving_material"]
    cp = np.sqrt((material.lmbda + 2 * material.mu) / material.rho)
    zp, zs = normal * material.rho * cp, tangential * np.sqrt(material.rho * material.mu)
    coords = np.asarray(model["moving"].mesh.coords)
    back = np.flatnonzero(coords[:, 0] < 1e-9)
    back = back[np.argsort(coords[back, 1])]
    lengths = np.diff(coords[back, 1])
    width = np.r_[lengths / 2, 0.0] + np.r_[0.0, lengths / 2]
    dashpots = np.zeros(m.size)
    dashpots[2 * back], dashpots[2 * back + 1] = zp * width, zs * width
    plastic, u, v = state["plastic_slip"], state["u"].copy(), np.zeros(m.size)

    def acceleration(u, v, actuator):
        f = np.asarray(model["force_normal"]) - k @ (u + beta * v)
        gap = actuator - u[face].mean()
        f += unit * (max(spring * gap - zp * v[face].mean(), 0.0) if gap > 0.0 else 0.0) - dashpots * v
        normal, shear = w * kn * (u[a] - u[b]), w * kt * (u[a + 1] - u[b + 1] - plastic)
        for dofs, force in ((a, normal), (a + 1, shear)):
            np.add.at(f, dofs, -force)
        for dofs, force in ((b, normal), (b + 1, shear)):
            np.add.at(f, dofs, force)
        acc = f / m
        acc[face] = f[face].sum() / m[face].sum()
        acc[fixed] = 0.0
        return acc

    schedule = np.concatenate([np.asarray(model["shear_displacement_pressure"]),
                               np.asarray(model["shear_displacement_shear"])])
    v = 0.5 * dt * acceleration(u, v, schedule[0])
    for actuator in schedule:
        u = u + dt * v
        v = v + dt * acceleration(u, v, actuator)
    return u, v


@pytest.fixture
def x64():
    import jax

    before = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


DAMPING = ({}, dict(stiffness_damping_time=3e-7),  # zeta ~ 0.1 at the 20 mm element frequency
           dict(boundary_damping_normal=1.0, boundary_damping_tangential=0.2))


def test_damping_matches_a_reference_integration(tmp_path, x64):
    case, cfg, _, _ = load_lsw_case(SOURCE)
    case = replace(case, friction=replace(case.friction, mu_s=50.0, mu_k=40.0))  # never slides
    finals = []
    for index, options in enumerate(DAMPING):
        run_cfg = _static_spring_cfg(cfg, dtype="float64", shear_displacement_s_override=0.05, **options)
        path = tmp_path / f"damping{index}.h5"
        run_simulation_dumped(case, run_cfg, path, frames_per_phase=4, shear_frames_per_phase=4)
        with h5py.File(path) as h5:
            for name in ("stiffness_damping_time", "boundary_damping_normal", "boundary_damping_tangential"):
                assert h5.attrs[name] == options.get(name, 0.0)
            finals.append((h5["final_state/u"][:], h5["final_state/v_half"][:]))
        reference = _reference_run(build_case_model(case, run_cfg), run_cfg, run_cfg.stiffness_damping_time,
                                   run_cfg.boundary_damping_normal, run_cfg.boundary_damping_tangential)
        for got, expected in zip(finals[-1], reference):
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10 * np.abs(expected).max())
    # The damping must matter here, otherwise the comparison proves nothing.
    undamped = finals[0][1]
    for _, velocity in finals[1:]:
        assert np.abs(velocity - undamped).max() > 1e-3 * np.abs(undamped).max()


def test_boundary_damping_is_validated():
    case, cfg, _, _ = load_lsw_case(SOURCE)
    assert cfg.boundary_damping_normal == cfg.boundary_damping_tangential == 0.0
    with pytest.raises(ValueError, match="boundary_damping_normal"):
        build_case_model(case, _static_spring_cfg(cfg, boundary_damping_normal=-1.0))
    with pytest.raises(ValueError, match="too stiff"):
        build_case_model(case, _static_spring_cfg(cfg, boundary_damping_normal=1e4))
