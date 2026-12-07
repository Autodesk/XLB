"""
Tests of the multiphysics layer: modules, couplings and the coupled solver.

The coupled solver must reproduce the hand-written coupling loop it replaces, give the same
result on JAX and Warp, keep one-way couplings one-way, and hand the scalar the physical
(force-corrected) velocity, which is what keeps a conductive state at rest.
"""

import pytest
import numpy as np
import warp as wp
import xlb
import xlb.velocity_set
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.helper import omega_from_diffusivity
from xlb.operator.boundary_condition import EquilibriumBC, HalfwayBounceBackBC, ScalarDirichletBC, ScalarNeumannBC
from xlb.operator.force import BoussinesqForce, ForceCorrectedVelocity
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.stepper import IncompressibleNavierStokesStepper, ScalarTransportStepper, ThermalStepper
from xlb.precision_policy import PrecisionPolicy
from xlb.multiphysics import (
    FlowModule,
    ScalarModule,
    AdvectionCoupling,
    BoussinesqCoupling,
    FunctionCoupling,
    CoupledSolver,
)
from xlb.physics.thermal import mixed_convection, natural_convection, wall_nusselt

PRECISION = PrecisionPolicy.FP64FP64
BACKENDS = [ComputeBackend.JAX, ComputeBackend.WARP]


def init_xlb_env(compute_backend):
    flow_velocity_set = xlb.velocity_set.D2Q9(precision_policy=PRECISION, compute_backend=compute_backend)
    xlb.init(velocity_set=flow_velocity_set, default_backend=compute_backend, default_precision_policy=PRECISION)
    return xlb.velocity_set.D2Q5(precision_policy=PRECISION, compute_backend=compute_backend)


def to_numpy(field, compute_backend):
    if compute_backend == ComputeBackend.WARP:
        return field.numpy()[..., 0]
    return np.asarray(field)


def cavity_steppers(compute_backend, n, forced=True, lid_velocity=0.0):
    """Flow and scalar steppers of a differentially heated cavity (hot left, cold right)."""
    thermal_velocity_set = init_xlb_env(compute_backend)
    grid = grid_factory((n, n), compute_backend=compute_backend)
    box = grid.bounding_box_indices()
    box_no_edge = grid.bounding_box_indices(remove_edges=True)

    if lid_velocity:
        walls = np.unique(np.array([box["bottom"][i] + box["left"][i] + box["right"][i] for i in range(2)]), axis=-1).tolist()
        flow_bcs = [HalfwayBounceBackBC(indices=walls), EquilibriumBC(rho=1.0, u=(lid_velocity, 0.0), indices=box_no_edge["top"])]
    else:
        walls = np.unique(np.array([box["bottom"][i] + box["top"][i] + box["left"][i] + box["right"][i] for i in range(2)]), axis=-1).tolist()
        flow_bcs = [HalfwayBounceBackBC(indices=walls)]
    flow_stepper = IncompressibleNavierStokesStepper(
        grid=grid, boundary_conditions=flow_bcs, collision_type="BGK", force_vector=np.zeros(2) if forced else None
    )
    thermal_bcs = [
        ScalarDirichletBC(value=1.0, indices=box["left"]),
        ScalarDirichletBC(value=0.0, indices=box["right"]),
        ScalarNeumannBC(flux=0.0, indices=[box_no_edge["bottom"][i] + box_no_edge["top"][i] for i in range(2)]),
    ]
    return grid, flow_stepper, thermal_bcs, thermal_velocity_set


OMEGA_FLOW = 1.0 / (3.0 * 0.05 + 0.5)
OMEGA_THERMAL = omega_from_diffusivity(0.05)
BUOYANCY = (0.0, 1e-3)


def coupled_cavity(compute_backend, n=24, num_steps=600):
    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(compute_backend, n)
    flow = FlowModule(flow_stepper, omega=OMEGA_FLOW)
    thermal = ScalarModule(
        ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set),
        omega=OMEGA_THERMAL,
        phi_init=0.5,
        name="temperature",
    )
    solver = CoupledSolver(
        modules=[flow, thermal],
        couplings=[AdvectionCoupling(flow, thermal), BoussinesqCoupling(thermal, flow, buoyancy=BUOYANCY, reference_value=0.5)],
    )
    solver.run(num_steps)
    return solver


def hand_written_cavity(n=24, num_steps=600):
    """The coupling loop of the historical examples, with ThermalStepper (JAX)."""
    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(ComputeBackend.JAX, n)
    thermal_stepper = ThermalStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set)
    f_0, f_1, bc_mask, missing_mask = flow_stepper.prepare_fields()
    g_0, g_1, bc_mask_t, missing_mask_t = thermal_stepper.prepare_fields(phi_init=0.5)
    u, source = thermal_stepper.prepare_aux_fields()
    macroscopic, corrected = Macroscopic(), ForceCorrectedVelocity()
    boussinesq = BoussinesqForce(buoyancy=BUOYANCY, reference_value=0.5)
    force = np.zeros((2, n, n))
    for i in range(num_steps):
        f_0, f_1 = flow_stepper(f_0, f_1, bc_mask, missing_mask, OMEGA_FLOW, i, force)
        f_0, f_1 = f_1, f_0
        _, u = macroscopic(f_0)
        u = corrected(u, force)
        g_0, g_1 = thermal_stepper(g_0, g_1, u, source, bc_mask_t, missing_mask_t, OMEGA_THERMAL, i)
        g_0, g_1 = g_1, g_0
        force = boussinesq(np.asarray(g_0).sum(axis=0, keepdims=True))
    return np.asarray(g_0).sum(axis=0), np.asarray(u)


def test_coupled_solver_reproduces_the_hand_written_loop():
    solver = coupled_cavity(ComputeBackend.JAX)
    t_ref, u_ref = hand_written_cavity()

    t, u = to_numpy(solver["temperature"].phi, ComputeBackend.JAX)[0], to_numpy(solver["temperature"].u, ComputeBackend.JAX)
    assert np.abs(u_ref).max() > 1e-4
    assert np.allclose(t, t_ref, atol=1e-13)
    assert np.allclose(u, u_ref, atol=1e-15)


def test_coupled_solver_warp_matches_jax():
    results = {}
    for compute_backend in BACKENDS:
        solver = coupled_cavity(compute_backend)
        thermal = solver["temperature"]
        results[compute_backend] = (to_numpy(thermal.phi, compute_backend)[0], to_numpy(thermal.u, compute_backend))

    t_jax, u_jax = results[ComputeBackend.JAX]
    t_warp, u_warp = results[ComputeBackend.WARP]
    # Warm fluid rises next to the hot wall, cold fluid sinks next to the cold one
    n = t_jax.shape[0]
    assert u_jax[1, 1, n // 2] > 0.0 and u_jax[1, n - 2, n // 2] < 0.0
    assert np.allclose(t_warp, t_jax, atol=1e-13)
    assert np.allclose(u_warp, u_jax, atol=1e-15)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_flow_velocity_after_a_step_is_the_advecting_velocity(compute_backend):
    """FlowModule.macroscopic corrects with the force of the last step, not the next one.

    The Boussinesq coupling writes the force of the next step after the scalar has stepped; on
    Warp it writes into a second buffer so that the force contained in f_0 is still available.
    """
    solver = coupled_cavity(compute_backend, num_steps=50)
    flow, thermal = solver["flow"], solver["temperature"]
    assert flow.force is not flow.applied_force
    _, u = flow.macroscopic()
    assert np.array_equal(to_numpy(u, compute_backend), to_numpy(thermal.u, compute_backend))


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_one_way_coupling_leaves_the_flow_untouched(compute_backend):
    """A passive scalar does not change the flow: the coupled flow equals the flow alone."""
    n, num_steps = 20, 300

    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(compute_backend, n, forced=False, lid_velocity=0.05)
    flow = FlowModule(flow_stepper, omega=OMEGA_FLOW)
    thermal = ScalarModule(ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set), omega=OMEGA_THERMAL)
    CoupledSolver([flow, thermal], [AdvectionCoupling(flow, thermal)]).run(num_steps)

    alone = FlowModule(cavity_steppers(compute_backend, n, forced=False, lid_velocity=0.05)[1], omega=OMEGA_FLOW)
    CoupledSolver([alone]).run(num_steps)

    assert np.abs(to_numpy(thermal.phi, compute_backend)[0, n // 2] - 0.0).max() > 1e-3
    assert np.array_equal(to_numpy(flow.f_0, compute_backend), to_numpy(alone.f_0, compute_backend))


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_buoyant_acceleration_advects_a_dye_by_the_exact_distance(compute_backend):
    """Three modules: a flow, a uniform buoyant scalar and a passive dye, in a periodic box.

    The uniform scalar gives a uniform buoyancy force F, so the fluid accelerates uniformly. The
    physical velocity of step k is (k + 1/2) F, and the dye (BGK at omega = 1, whose centroid
    moves by exactly u per collision) is displaced by F * m^2 / 2 after m collisions, the
    continuous result. Advecting it with the uncorrected velocity of the post-collision
    populations, (k + 1) F, would displace it by F * m * (m + 1) / 2 instead. The stored phi is
    the moment of the streamed populations of the last step, so it carries m = n - 1 collisions.
    """
    thermal_velocity_set = init_xlb_env(compute_backend)
    nx, ny, num_steps, force = 256, 3, 400, 6e-5
    grid = grid_factory((nx, ny), compute_backend=compute_backend)

    flow = FlowModule(IncompressibleNavierStokesStepper(grid=grid, collision_type="BGK", force_vector=np.zeros(2)), omega=1.2)
    temperature = ScalarModule(ScalarTransportStepper(grid=grid, velocity_set=thermal_velocity_set), omega=1.0, phi_init=1.0, name="temperature")
    x = np.arange(nx)
    x0, sigma = 64.0, 4.0
    blob = np.broadcast_to(np.exp(-0.5 * ((x - x0) / sigma) ** 2)[:, None], (nx, ny))[None].copy()
    dye = ScalarModule(ScalarTransportStepper(grid=grid, velocity_set=thermal_velocity_set), omega=1.0, phi_init=blob, name="dye")

    solver = CoupledSolver(
        modules=[flow, temperature, dye],
        couplings=[
            AdvectionCoupling(flow, temperature),
            AdvectionCoupling(flow, dye),
            BoussinesqCoupling(temperature, flow, buoyancy=(force, 0.0), reference_value=0.0),
        ],
    )
    solver.run(num_steps)

    profile = to_numpy(dye.phi, compute_backend)[0, :, 1]
    collisions = num_steps - 1
    expected_shift = force * collisions**2 / 2.0
    centre = x0 + expected_shift
    x_unwrapped = (x - centre + nx / 2) % nx - nx / 2 + centre
    centroid = np.sum(profile * x_unwrapped) / np.sum(profile)

    assert np.allclose(to_numpy(dye.u, compute_backend)[0], (num_steps - 0.5) * force, rtol=1e-10)
    assert abs(centroid - centre) < 1e-9
    assert abs(force * collisions * (collisions + 1) / 2.0 - expected_shift) > 1e-2


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_boussinesq_coupling_requires_a_forced_flow(compute_backend):
    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(compute_backend, 8, forced=False)
    flow = FlowModule(flow_stepper, omega=1.0)
    thermal = ScalarModule(ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set), omega=1.0)
    with pytest.raises(ValueError, match="force_vector"):
        BoussinesqCoupling(thermal, flow, buoyancy=(0.0, 1e-3))


def test_solver_validates_modules_and_couplings():
    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(ComputeBackend.JAX, 8)
    flow = FlowModule(flow_stepper, omega=1.0)
    thermal = ScalarModule(ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set), omega=1.0)

    with pytest.raises(ValueError, match="not part of the solver"):
        CoupledSolver([flow], [AdvectionCoupling(flow, thermal)])
    with pytest.raises(ValueError, match="unique"):
        CoupledSolver([flow, FlowModule(cavity_steppers(ComputeBackend.JAX, 8)[1], omega=1.0)])
    with pytest.raises(TypeError, match="ScalarTransportStepper"):
        ScalarModule(ThermalStepper(grid=grid, boundary_conditions=[], velocity_set=thermal_velocity_set), omega=1.0)


def test_function_coupling_and_callback_order():
    """Couplings run right after their source module, and the callback sees every interval."""
    grid, flow_stepper, thermal_bcs, thermal_velocity_set = cavity_steppers(ComputeBackend.JAX, 8)
    flow = FlowModule(flow_stepper, omega=1.0)
    thermal = ScalarModule(ScalarTransportStepper(grid=grid, boundary_conditions=thermal_bcs, velocity_set=thermal_velocity_set), omega=1.0)

    log = []
    solver = CoupledSolver(
        [flow, thermal],
        [
            FunctionCoupling(flow, thermal, lambda source, target, t: log.append(("flow", t))),
            FunctionCoupling(thermal, flow, lambda source, target, t: log.append(("thermal", t))),
        ],
    )
    assert log == [("flow", 0), ("thermal", 0)]
    calls = []
    solver.run(5, callback=calls.append, interval=2)
    assert log[2:6] == [("flow", 0), ("thermal", 0), ("flow", 1), ("thermal", 1)]
    assert calls == [0, 2, 4]
    solver.run(3, callback=calls.append, interval=2)
    assert calls == [0, 2, 4, 6, 7] and solver.timestep == 8


def test_convection_scaling():
    params = natural_convection(rayleigh=1e5, prandtl=0.71, length=128, free_fall_velocity=0.1)
    # Ra = g beta dT L^3 / (nu alpha) and Pr = nu / alpha
    assert np.isclose(params.buoyancy * 128**3 / (params.viscosity * params.diffusivity), 1e5)
    assert np.isclose(params.prandtl, 0.71)

    params = mixed_convection(reynolds=150.0, prandtl=0.71, richardson=5.0, velocity=0.05, length=127)
    assert np.isclose(0.05 * 127 / params.viscosity, 150.0)
    assert np.isclose(params.buoyancy * 127 / 0.05**2, 5.0)
    d3q7 = xlb.velocity_set.D3Q7(precision_policy=PRECISION, compute_backend=ComputeBackend.JAX)
    assert np.isclose(params.omega_thermal(d3q7), omega_from_diffusivity(params.diffusivity, cs2=0.25))


def test_wall_nusselt_is_exact_for_a_quadratic_profile():
    """The second-order estimate is exact for a parabola, the first-order one for a line."""
    n = 12
    y = np.arange(n) + 0.5
    linear = np.tile(1.0 - y / n, (5, 1))
    parabola = np.tile(1.0 - y / n + 0.3 * (y / n) ** 2, (5, 1))
    assert np.allclose(wall_nusselt(linear, "bottom", 1.0, 1.0, n, order=1), 1.0)
    assert np.allclose(wall_nusselt(parabola, "bottom", 1.0, 1.0, n, order=2), 1.0)
    assert np.allclose(wall_nusselt(linear[:, ::-1], "top", 1.0, 1.0, n, order=2), 1.0)
    assert np.allclose(wall_nusselt(linear.T, "left", 1.0, 1.0, n, order=2), 1.0)


if __name__ == "__main__":
    pytest.main()
