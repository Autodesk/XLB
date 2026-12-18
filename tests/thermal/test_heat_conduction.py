"""
Tests of the heat conduction solver on JAX and Warp: a layered slab with a uniform source against
the analytic profile, and the energy balance of a transient with a source in an adiabatic box.
"""

import numpy as np
import pytest
import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.physics.thermal import HeatConductionSolver

PRECISION = xlb.PrecisionPolicy.FP64FP64
BACKENDS = [ComputeBackend.JAX, ComputeBackend.WARP]


def init_xlb_env(compute_backend):
    vel_set = xlb.velocity_set.D2Q5(precision_policy=PRECISION, compute_backend=compute_backend)
    xlb.init(default_precision_policy=PRECISION, default_backend=compute_backend, velocity_set=vel_set)


def slab_faces(nx, ny):
    """Isothermal wall at the last column, adiabatic walls on the other faces (corners are isothermal)."""
    isothermal = np.stack([np.full(ny, nx - 1), np.arange(ny)])
    bottom_top = np.concatenate(
        [np.stack([np.arange(nx - 1), np.zeros(nx - 1, int)]), np.stack([np.arange(nx - 1), np.full(nx - 1, ny - 1)])], axis=1
    )
    left = np.stack([np.zeros(ny - 2, int), np.arange(1, ny - 1)])
    return isothermal, np.concatenate([bottom_top, left], axis=1)


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_layered_slab_with_source_matches_analytic_profile(compute_backend):
    """k T'' = -q with an adiabatic wall at x = 0, T = T_w at x = L and two layers: T = T_w + int_x^L q s / k ds."""
    init_xlb_env(compute_backend)
    nx, ny, dx = 64, 4, 1.0
    L, a = nx * dx, 24 * dx
    k1, k2, q, wall = 0.5, 5.0, 2.0, 300.0
    x = (np.arange(nx) + 0.5) * dx
    conductivity = np.where(x < a, k1, k2)[:, None] * np.ones((1, ny))
    isothermal, adiabatic = slab_faces(nx, ny)
    solver = HeatConductionSolver(grid_factory((nx, ny), compute_backend=compute_backend), dx, conductivity, 1.0, isothermal, wall, adiabatic)
    T = solver.solve_steady(power=q, tol=1e-12)

    exact = wall + np.where(x < a, q * (L**2 - a**2) / (2 * k2) + q * (a**2 - x**2) / (2 * k1), q * (L**2 - x**2) / (2 * k2))
    rise = exact.max() - wall
    assert np.abs(T[:, 1] - exact).max() < 5e-3 * rise
    assert np.abs(T[:, 0] - T[:, -1]).max() < 1e-9 * rise


@pytest.mark.parametrize("compute_backend", BACKENDS)
def test_transient_conserves_energy_in_an_adiabatic_box(compute_backend):
    """With adiabatic walls the energy rho cp T grows by q dt per node and step, whatever the conductivity field.

    The temperature of the solver is that of the middle of the last step, half a step behind the clock.
    """
    init_xlb_env(compute_backend)
    n, dx, dt, q = 24, 2.0, 1e-3, 3.0
    rng = np.random.default_rng(0)
    conductivity = 1.0 + 4.0 * rng.random((n, n))
    heat_capacity = 0.75
    box = np.array([(i, j) for i in range(n) for j in range(n) if i in (0, n - 1) or j in (0, n - 1)]).T
    solver = HeatConductionSolver(grid_factory((n, n), compute_backend=compute_backend), dx, conductivity, heat_capacity, adiabatic_indices=box)
    solver.set_temperature(300.0 + 10.0 * rng.random((n, n)))
    solver.set_power(q)
    solver.set_time_step(dt)
    energy = lambda: float((heat_capacity * solver.temperature()).sum())  # noqa: E731
    before = energy()
    solver.advance(0.1)
    assert solver.time == pytest.approx(0.1)
    assert energy() - before == pytest.approx(q * (0.1 - 0.5 * dt) * n * n, rel=1e-4)
