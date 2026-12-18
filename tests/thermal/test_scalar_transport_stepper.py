"""
Tests of the generic advection-diffusion-reaction stepper.

ThermalStepper is the special case without reaction and is covered by the other thermal tests;
these tests exercise what ScalarTransportStepper adds: the reaction term, the TRT collision,
the second-order source and the macroscopic scalar it returns, on JAX and Warp.
"""

import pytest
import numpy as np
import warp as wp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.helper import omega_from_diffusivity, diffusivity_from_omega
from xlb.operator.boundary_condition import ScalarDirichletBC, ScalarNeumannBC
from xlb.operator.collision import trt_omega_plus
from xlb.operator.stepper import ScalarTransportStepper

PRECISION = xlb.PrecisionPolicy.FP64FP64
BACKENDS = [ComputeBackend.JAX, ComputeBackend.WARP]


def init_xlb_env(compute_backend, velocity_set=xlb.velocity_set.D2Q5):
    vel_set = velocity_set(precision_policy=PRECISION, compute_backend=compute_backend)
    xlb.init(default_precision_policy=PRECISION, default_backend=compute_backend, velocity_set=vel_set)


def to_numpy(field, compute_backend):
    """Field as a NumPy array with the JAX layout (no trailing z axis in 2D on Warp)."""
    if compute_backend == ComputeBackend.WARP:
        return field.numpy()[..., 0]
    return np.asarray(field)


def fill(field, values, compute_backend):
    """Set a field from a NumPy array of the JAX layout."""
    values = np.broadcast_to(np.asarray(values, dtype=np.float64), to_numpy(field, compute_backend).shape)
    if compute_backend == ComputeBackend.WARP:
        wp.copy(field, wp.array(np.ascontiguousarray(values[..., None]), dtype=field.dtype, device=field.device))
        return field
    return field.at[...].set(values)


def run(stepper, g_0, g_1, u, source, reaction, phi, bc_mask, missing_mask, omega, num_steps):
    for i in range(num_steps):
        g_0, g_1, phi = stepper(g_0, g_1, u, source, bc_mask, missing_mask, omega, i, reaction=reaction, phi=phi)
        g_0, g_1 = g_1, g_0
    return g_0, phi


@pytest.mark.parametrize("compute_backend", BACKENDS)
@pytest.mark.parametrize("collision_type", ["BGK", "TRT"])
def test_uniform_decay_follows_the_implicit_update(compute_backend, collision_type):
    """A uniform scalar with a linear reaction decays by the trapezoidal factor every step.

    Without gradients only the reaction acts: m_{n+1} = m_n + R phi_n with phi_n = m_n / (1 - R/2),
    i.e. m_{n+1} = m_n (1 + R/2) / (1 - R/2), the Crank-Nicolson update of d(phi)/dt = R phi.
    """
    init_xlb_env(compute_backend)
    grid = grid_factory((8, 8), compute_backend=compute_backend)
    stepper = ScalarTransportStepper(grid=grid, collision_type=collision_type, reaction=True)

    rate, num_steps, phi_init = -0.02, 200, 1.0
    g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=phi_init)
    u, source, reaction, phi = stepper.prepare_aux_fields()
    reaction = fill(reaction, rate, compute_backend)

    g_0, phi = run(stepper, g_0, g_1, u, source, reaction, phi, bc_mask, missing_mask, omega_from_diffusivity(0.1), num_steps)

    growth = (1.0 + 0.5 * rate) / (1.0 - 0.5 * rate)
    expected = phi_init * growth ** (num_steps - 1) / (1.0 - 0.5 * rate)
    assert np.allclose(to_numpy(phi, compute_backend), expected, rtol=1e-12)
    # Second order in time: the update tracks exp(R t), evaluated at the time of phi_n
    assert np.isclose(expected, phi_init * np.exp(rate * (num_steps - 0.5)), rtol=1e-4)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_source_and_reaction_reach_their_balance(compute_backend):
    """With R phi + Q = 0 at equilibrium, a uniform scalar relaxes to phi = -Q / R."""
    init_xlb_env(compute_backend)
    grid = grid_factory((6, 6), compute_backend=compute_backend)
    stepper = ScalarTransportStepper(grid=grid, reaction=True)

    g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.0)
    u, source, reaction, phi = stepper.prepare_aux_fields()
    source = fill(source, 3e-3, compute_backend)
    reaction = fill(reaction, -0.05, compute_backend)

    g_0, phi = run(stepper, g_0, g_1, u, source, reaction, phi, bc_mask, missing_mask, 1.0, 2000)
    assert np.allclose(to_numpy(phi, compute_backend), 3e-3 / 0.05, rtol=1e-12)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_trt_with_equal_rates_is_bgk(compute_backend):
    """With the magic parameter (1/omega - 1/2)^2 the two TRT rates coincide and TRT is BGK."""
    init_xlb_env(compute_backend)
    nx, ny = 24, 16
    omega = 1.3
    grid = grid_factory((nx, ny), compute_backend=compute_backend)
    box = grid.bounding_box_indices()

    results = []
    for collision_type, magic in [("BGK", 0.25), ("TRT", (1.0 / omega - 0.5) ** 2)]:
        bcs = [ScalarDirichletBC(value=1.0, indices=box["bottom"]), ScalarNeumannBC(flux=0.0, indices=box["top"])]
        stepper = ScalarTransportStepper(grid=grid, boundary_conditions=bcs, collision_type=collision_type, magic=magic)
        assert np.isclose(stepper.relaxation_rates(omega)[0], omega)
        g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.0)
        u, source, _, phi = stepper.prepare_aux_fields()
        u = fill(u, np.array([0.03, 0.01])[:, None, None], compute_backend)
        g_0, phi = run(stepper, g_0, g_1, u, source, None, phi, bc_mask, missing_mask, omega, 300)
        results.append(to_numpy(phi, compute_backend))

    assert np.abs(results[0]).max() > 0.5
    assert np.allclose(results[0], results[1], atol=1e-14)


def test_trt_steady_state_does_not_depend_on_the_relaxation_rate():
    """Steady TRT solutions depend on the magic parameter only, not on omega (Ginzburg).

    Conduction with a uniform source between two cold walls: with Q / D fixed the physical
    problem is the same for any omega. TRT gives the same profile to round-off, BGK does not
    (its effective wall location depends on omega).
    """
    init_xlb_env(ComputeBackend.JAX)
    nx, ny = 4, 10
    grid = grid_factory((nx, ny))
    box = grid.bounding_box_indices()

    def steady_profile(collision_type, omega, num_steps):
        bcs = [ScalarDirichletBC(value=0.0, indices=box["bottom"]), ScalarDirichletBC(value=0.0, indices=box["top"])]
        stepper = ScalarTransportStepper(grid=grid, boundary_conditions=bcs, collision_type=collision_type, magic=0.25)
        g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.0)
        u, source, _, phi = stepper.prepare_aux_fields()
        source = source + 1e-3 * diffusivity_from_omega(omega)
        g_0, phi = run(stepper, g_0, g_1, u, source, None, phi, bc_mask, missing_mask, omega, num_steps)
        return np.asarray(phi)[0, nx // 2]

    trt = [steady_profile("TRT", 1.0, 4000), steady_profile("TRT", 1.5, 12000)]
    bgk = [steady_profile("BGK", 1.0, 4000), steady_profile("BGK", 1.5, 12000)]

    assert np.abs(trt[0] - trt[1]).max() < 1e-12
    assert np.abs(bgk[0] - bgk[1]).max() > 1e-4


@pytest.mark.parametrize("collision_type,reaction", [("BGK", False), ("TRT", False), ("BGK", True), ("TRT", True)])
def test_warp_matches_jax(collision_type, reaction):
    """Every variant of the fused Warp kernel against the JAX operator chain.

    All four variants are compiled in the same process, which also guards against Warp reusing
    the binary of one variant for another.
    """
    nx, ny, num_steps = 20, 14, 400
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    velocity = np.stack([0.04 * np.sin(2 * np.pi * y / ny), 0.02 * np.cos(2 * np.pi * x / nx)])
    source_field = 1e-4 * (1.0 + np.sin(2 * np.pi * x / nx))[None]
    reaction_field = -0.01 * (1.0 + 0.5 * np.cos(2 * np.pi * y / ny))[None]

    results = {}
    for compute_backend in BACKENDS:
        init_xlb_env(compute_backend)
        grid = grid_factory((nx, ny), compute_backend=compute_backend)
        box = grid.bounding_box_indices()
        box_no_edge = grid.bounding_box_indices(remove_edges=True)
        bcs = [
            ScalarDirichletBC(value=1.0, indices=box["left"]),
            ScalarDirichletBC(value=0.0, indices=box["right"]),
            ScalarNeumannBC(flux=1e-4, indices=[box_no_edge["bottom"][i] + box_no_edge["top"][i] for i in range(2)]),
        ]
        stepper = ScalarTransportStepper(grid=grid, boundary_conditions=bcs, collision_type=collision_type, magic=3.0 / 16.0, reaction=reaction)
        g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.5)
        u, source, reaction_coefficient, phi = stepper.prepare_aux_fields()
        u = fill(u, velocity, compute_backend)
        source = fill(source, source_field, compute_backend)
        if reaction:
            reaction_coefficient = fill(reaction_coefficient, reaction_field, compute_backend)
        g_0, phi = run(stepper, g_0, g_1, u, source, reaction_coefficient, phi, bc_mask, missing_mask, omega_from_diffusivity(0.05), num_steps)
        results[compute_backend] = to_numpy(phi, compute_backend)

    assert np.abs(results[ComputeBackend.JAX] - 0.5).max() > 0.1
    assert np.allclose(results[ComputeBackend.WARP], results[ComputeBackend.JAX], atol=1e-13)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_phi_includes_half_the_source(compute_backend):
    """The returned scalar is the zeroth moment of the post-streaming populations plus S / 2."""
    init_xlb_env(compute_backend)
    grid = grid_factory((6, 6), compute_backend=compute_backend)
    stepper = ScalarTransportStepper(grid=grid)
    g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.25)
    u, source, _, phi = stepper.prepare_aux_fields()
    source = fill(source, 1e-2, compute_backend)

    g_0, g_1, phi = stepper(g_0, g_1, u, source, bc_mask, missing_mask, 1.0, 0, phi=phi)
    assert np.allclose(to_numpy(phi, compute_backend), 0.25 + 0.5e-2, rtol=1e-14)
    # The populations gain the whole source of the step
    assert np.allclose(to_numpy(g_1, compute_backend).sum(axis=0), 0.25 + 1e-2, rtol=1e-14)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_reaction_field_must_match_the_construction(compute_backend):
    init_xlb_env(compute_backend)
    grid = grid_factory((6, 6), compute_backend=compute_backend)

    plain = ScalarTransportStepper(grid=grid)
    g_0, g_1, bc_mask, missing_mask = plain.prepare_fields()
    u, source, reaction, phi = plain.prepare_aux_fields()
    assert reaction is None
    with pytest.raises(Exception, match="requires the stepper to be built with reaction=True"):
        plain(g_0, g_1, u, source, bc_mask, missing_mask, 1.0, 0, reaction=source, phi=phi)

    reactive = ScalarTransportStepper(grid=grid, reaction=True)
    g_0, g_1, bc_mask, missing_mask = reactive.prepare_fields()
    u, source, reaction, phi = reactive.prepare_aux_fields()
    with pytest.raises(Exception, match="needs a reaction field"):
        reactive(g_0, g_1, u, source, bc_mask, missing_mask, 1.0, 0, phi=phi)


def test_trt_omega_plus_sets_the_magic_parameter():
    for omega_minus in [0.6, 1.0, 1.8]:
        for magic in [1.0 / 4.0, 1.0 / 6.0, 3.0 / 16.0]:
            omega_plus = trt_omega_plus(omega_minus, magic)
            assert np.isclose((1.0 / omega_plus - 0.5) * (1.0 / omega_minus - 0.5), magic)


if __name__ == "__main__":
    pytest.main()


def test_trt_rates_from_diffusivity_give_the_requested_diffusivity_and_magic_parameter():
    """The odd rate sets D = cs2 (1/omega_minus - 1/2) and the even rate the magic parameter, for D2Q5 and D3Q7."""
    from xlb.operator.collision import trt_rates_from_diffusivity

    for cs2 in (1.0 / 3.0, 0.25):
        for diffusivity, magic in [(0.02, 0.25), (0.3, 1.0 / 12.0), (0.1, 3.0 / 16.0)]:
            omega_plus, omega_minus = trt_rates_from_diffusivity(diffusivity, magic, cs2)
            assert cs2 * (1.0 / omega_minus - 0.5) == pytest.approx(diffusivity, rel=1e-12)
            assert (1.0 / omega_plus - 0.5) * (1.0 / omega_minus - 0.5) == pytest.approx(magic, rel=1e-12)
            assert omega_plus == pytest.approx(trt_omega_plus(omega_minus, magic), rel=1e-12)
    # the velocity set can be passed instead of cs2
    init_xlb_env(ComputeBackend.JAX, xlb.velocity_set.D3Q7)
    vs = xlb.velocity_set.D3Q7(precision_policy=PRECISION, compute_backend=ComputeBackend.JAX)
    assert trt_rates_from_diffusivity(0.1, 0.25, vs) == pytest.approx(trt_rates_from_diffusivity(0.1, 0.25, 0.25), rel=1e-12)


def test_steppers_with_different_boundary_conditions_do_not_share_a_kernel():
    """Two Warp steppers with the same number of boundary conditions of different types give different results.

    The boundary conditions are chained in Python so that their ids enter the hash of the compiled kernel; a loop over
    ``wp.static`` indices of the list would leave them out, and a Neumann stepper could reuse the binary of a Dirichlet one.
    """
    init_xlb_env(ComputeBackend.WARP)
    grid = grid_factory((12, 12), compute_backend=ComputeBackend.WARP)
    box = grid.bounding_box_indices()
    results = []
    for bc in (ScalarDirichletBC(value=1.0, indices=box["bottom"]), ScalarNeumannBC(flux=0.0, indices=box["bottom"])):
        stepper = ScalarTransportStepper(grid=grid, boundary_conditions=[bc])
        g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.0)
        u, source, _, phi = stepper.prepare_aux_fields()
        g_0, phi = run(stepper, g_0, g_1, u, source, None, phi, bc_mask, missing_mask, 1.0, 50)
        results.append(to_numpy(phi, ComputeBackend.WARP))
    assert np.abs(results[0]).max() > 0.1  # the Dirichlet wall heated the box
    assert np.abs(results[1]).max() < 1e-12  # the adiabatic wall did not
