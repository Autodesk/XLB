"""
Tests of the Robin boundary condition of a scalar on JAX and Warp.

Steady diffusion between a Dirichlet wall and a Robin wall is linear in the bulk; the Robin relation
phi_w - phi_ext = -d dphi/dn at the wall, the Dirichlet limit (d = 0) and the zero-gradient limit
(d -> infinity) are checked on the profile.
"""

import numpy as np
import pytest
import warp as wp
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.operator.boundary_condition import ScalarDirichletBC, ScalarRobinBC
from xlb.operator.stepper import ScalarTransportStepper

PRECISION = xlb.PrecisionPolicy.FP64FP64
BACKENDS = [ComputeBackend.JAX, ComputeBackend.WARP]


def init_xlb_env(compute_backend):
    vel_set = xlb.velocity_set.D2Q5(precision_policy=PRECISION, compute_backend=compute_backend)
    xlb.init(default_precision_policy=PRECISION, default_backend=compute_backend, velocity_set=vel_set)


def steady_profile(compute_backend, extrapolation_distance, ambient, omega=1.2, ny=16, num_steps=30000):
    """Profile along y of the steady diffusion with phi = 1 at the bottom wall and a Robin wall at the top."""
    init_xlb_env(compute_backend)
    nx = 4
    grid = grid_factory((nx, ny), compute_backend=compute_backend)
    box = grid.bounding_box_indices()
    bcs = [ScalarDirichletBC(value=1.0, indices=box["bottom"]), ScalarRobinBC(extrapolation_distance, ambient_value=ambient, indices=box["top"])]
    stepper = ScalarTransportStepper(grid=grid, boundary_conditions=bcs, collision_type="TRT", magic=0.25)
    g_0, g_1, bc_mask, missing_mask = stepper.prepare_fields(phi_init=0.5)
    u, source, _, phi = stepper.prepare_aux_fields()
    for i in range(num_steps):
        g_0, g_1, phi = stepper(g_0, g_1, u, source, bc_mask, missing_mask, omega, i, phi=phi)
        g_0, g_1 = g_1, g_0
    values = phi.numpy()[0, ..., 0] if compute_backend == ComputeBackend.WARP else np.asarray(phi)[0]
    return values[nx // 2]


def bulk_slope(profile):
    """Gradient per lattice unit of the linear bulk profile, away from the walls."""
    y = np.arange(profile.size)
    return np.polyfit(y[3:-3], profile[3:-3], 1)[0]


def exact_slope(ny, d, ambient):
    """Steady solution between the Dirichlet wall at y = -1/2 and the Robin wall at y = ny - 1/2: phi = 1 - (1 - ambient) (y + 1/2) / (ny + d)."""
    return -(1.0 - ambient) / (ny + d)


@pytest.mark.parametrize("compute_backend", BACKENDS)
@pytest.mark.parametrize("d", [0.5, 2.0, 8.0])
def test_robin_wall_sets_the_gradient_of_the_bulk(compute_backend, d):
    """The bulk gradient follows the Robin relation. The condition is first order (half-cell gradient), so the
    extrapolation distance is off by an amount of the order of one lattice unit, and so is the gradient by delta / (ny + d)."""
    ambient = 0.2
    slope = bulk_slope(steady_profile(compute_backend, d, ambient))
    assert slope == pytest.approx(exact_slope(16, d, ambient), rel=0.2)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_robin_error_decreases_with_the_domain_size(compute_backend):
    """The error on the gradient is that of a fixed shift of the wall, so it drops when the wall is far."""
    d, ambient = 2.0, 0.0
    errors = []
    for ny, steps in ((12, 15000), (36, 60000)):
        slope = bulk_slope(steady_profile(compute_backend, d, ambient, ny=ny, num_steps=steps))
        errors.append(abs(slope / exact_slope(ny, d, ambient) - 1.0))
    assert errors[1] < 0.6 * errors[0]


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_limits_are_dirichlet_and_zero_gradient(compute_backend):
    ambient = 0.25
    # d = 0: Dirichlet wall at the ambient value, so the profile spans 1 -> ambient over ny + 0 cells
    profile = steady_profile(compute_backend, 0.0, ambient)
    assert bulk_slope(profile) == pytest.approx(exact_slope(16, 0.0, ambient), rel=0.02)
    # d -> infinity: zero gradient, the profile is the Dirichlet value everywhere
    profile = steady_profile(compute_backend, 1e6, ambient)
    assert abs(bulk_slope(profile)) < 1e-4
    assert profile[3:] == pytest.approx(1.0, abs=1e-3)
