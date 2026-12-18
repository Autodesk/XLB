"""
Heat conduction in a heterogeneous solid with a volumetric source, steady and transient.
"""

import warnings

import numpy as np
import jax.numpy as jnp
import warp as wp

from xlb import DefaultConfig
from xlb.compute_backend import ComputeBackend
from xlb.helper import omega_from_diffusivity
from xlb.multiphysics import ScalarModule
from xlb.operator.boundary_condition import ScalarDirichletBC, ScalarNeumannBC
from xlb.operator.stepper import ScalarTransportStepper


class HeatConductionSolver:
    r"""Heat conduction :math:`\rho c_p \, \partial_t T = \nabla \cdot (k \nabla T) + q'''` on a uniform grid.

    The temperature is a diffusion scalar advanced by a :class:`~xlb.operator.stepper.ScalarTransportStepper`
    with a TRT collision. The conductivity is a field of the grid, so the relaxation rate varies from node to
    node at a fixed magic parameter, and the source :math:`q'''` can be changed between steps, e.g. by the
    fission power of a neutronics solver. The heat capacity is uniform: the scheme advances
    :math:`\partial_t T = \nabla \cdot (\alpha \nabla T) + q''' / \rho c_p` with :math:`\alpha = k / \rho c_p`,
    which is the energy equation only if :math:`\rho c_p` does not vary. Any consistent set of units works
    (cm, s, and an energy unit for :math:`q'''`, :math:`k` and :math:`\rho c_p`).

    Isothermal walls use :class:`~xlb.operator.boundary_condition.ScalarDirichletBC` and symmetry planes or
    adiabatic walls :class:`~xlb.operator.boundary_condition.ScalarNeumannBC`. Both sit halfway between the
    boundary node and the exterior, i.e. on the face of the cell of the node, and the grid nodes are the
    cell centres.

    **Lattice units.** With the lattice time step :math:`\Delta t` (s), the lattice diffusivity is
    :math:`\tilde{\alpha} = k \Delta t / (\rho c_p \Delta x^2)` and the lattice source
    :math:`\tilde{Q} = \Delta t \, q''' / (\rho c_p)`. A transient is followed with the physical time step,
    :meth:`set_time_step`; steady states do not depend on it, which :meth:`solve_steady` exploits by
    marching in pseudo-time with the largest step the relaxation rates allow.

    Parameters
    ----------
    grid : Grid
        Computational grid, the backend and precision being those of ``DefaultConfig``.
    dx : float
        Grid spacing (cm).
    conductivity : float | np.ndarray
        Thermal conductivity :math:`k`, a value or an array of shape ``grid.shape``.
    heat_capacity : float
        Uniform volumetric heat capacity :math:`\rho c_p`.
    isothermal_indices : list, optional (Default = None)
        Indices of the boundary nodes with a prescribed temperature, in the XLB ``[[x...], [y...]]`` format.
    isothermal_value : float, optional (Default = 0.0)
        Prescribed temperature.
    adiabatic_indices : list, optional (Default = None)
        Indices of the boundary nodes with zero flux, disjoint from the isothermal ones.
    temperature : float | np.ndarray, optional (Default = isothermal_value)
        Initial temperature.
    magic : float, optional (Default = 0.25)
        TRT magic parameter.
    """

    def __init__(
        self,
        grid,
        dx: float,
        conductivity,
        heat_capacity,
        isothermal_indices=None,
        isothermal_value: float = 0.0,
        adiabatic_indices=None,
        temperature=None,
        magic: float = 0.25,
    ):
        self.grid = grid
        self.dx = dx
        self.compute_backend = DefaultConfig.default_backend
        self.precision_policy = DefaultConfig.default_precision_policy
        self.velocity_set = DefaultConfig.velocity_set
        assert self.compute_backend in [ComputeBackend.JAX, ComputeBackend.WARP], "The heat conduction solver supports the JAX and Warp backends"

        shape = tuple(grid.shape)
        self.conductivity = np.broadcast_to(np.asarray(conductivity, dtype=np.float64), shape).copy()
        self.heat_capacity = float(heat_capacity)
        assert np.all(self.conductivity > 0.0) and self.heat_capacity > 0.0, "The conductivity and the heat capacity must be positive"
        self.diffusivity = self.conductivity / self.heat_capacity
        self.power = np.zeros(shape)
        self.time = 0.0
        self.dt = None

        bcs = []
        if isothermal_indices is not None:
            bcs.append(ScalarDirichletBC(isothermal_value, indices=np.asarray(isothermal_indices).tolist()))
        if adiabatic_indices is not None:
            bcs.append(ScalarNeumannBC(flux=0.0, indices=np.asarray(adiabatic_indices).tolist()))
        stepper = ScalarTransportStepper(grid, bcs, velocity_set=self.velocity_set, collision_type="TRT", magic=magic, variable_relaxation=True)
        initial = isothermal_value if temperature is None else temperature
        self.module = ScalarModule(stepper, omega=1.0, phi_init=0.0, name="temperature")
        self.set_temperature(initial)

    # ------------------------------------------------------------------ helpers
    def _field(self, values):
        values = np.ascontiguousarray(values[np.newaxis])
        if self.compute_backend == ComputeBackend.WARP:
            if self.grid.dim == 2:
                values = values[..., np.newaxis]
            return wp.array(np.ascontiguousarray(values), dtype=self.precision_policy.store_precision.wp_dtype)
        return jnp.asarray(values, dtype=self.precision_policy.store_precision.jax_dtype)

    def _numpy(self, field):
        if self.compute_backend == ComputeBackend.WARP:
            values = field.numpy()
            return (values[..., 0] if self.grid.dim == 2 else values)[0]
        return np.array(field)[0]

    def _write(self, name, values):
        """Replace a field of the module, in place on Warp, so that nothing else holds a stale copy."""
        new = self._field(values)
        if self.compute_backend == ComputeBackend.WARP and isinstance(getattr(self.module, name), wp.array):
            wp.copy(getattr(self.module, name), new)
        else:
            setattr(self.module, name, new)

    # ------------------------------------------------------------------ state
    def set_temperature(self, temperature):
        """Set the temperature (a value or an array of shape ``grid.shape``) and reset the populations to equilibrium."""
        temperature = np.broadcast_to(np.asarray(temperature, dtype=np.float64), tuple(self.grid.shape)).copy()
        self._write("phi", temperature)
        module = self.module
        module.g_0 = module.stepper._initialize_eq(module.g_0, module.phi)
        module.g_1 = module.stepper._initialize_eq(module.g_1, module.phi)

    def set_power(self, power):
        r"""Set the volumetric heat source :math:`q'''` (a value or an array of shape ``grid.shape``)."""
        self.power = np.broadcast_to(np.asarray(power, dtype=np.float64), tuple(self.grid.shape)).copy()
        if self.dt is not None:
            self._write("source", self.dt * self.power / self.heat_capacity)

    def set_time_step(self, dt: float):
        r"""Set the lattice time step :math:`\Delta t` (s), with the relaxation rates and the source it implies."""
        self.dt = dt
        lattice_diffusivity = self.diffusivity * dt / self.dx**2
        self._write("omega", omega_from_diffusivity(lattice_diffusivity, cs2=self.velocity_set))
        self._write("source", dt * self.power / self.heat_capacity)

    def temperature(self):
        """Temperature as a NumPy array of shape ``grid.shape``, at the middle of the last lattice step (half a step behind the clock)."""
        return self._numpy(self.module.phi)

    # ------------------------------------------------------------------ time stepping
    def step(self, n_steps: int = 1):
        """Advance by ``n_steps`` lattice steps of the current time step."""
        assert self.dt is not None, "Call set_time_step() first"
        for _ in range(n_steps):
            self.module.step(0)
        self.time += n_steps * self.dt

    def advance(self, duration: float):
        """Advance by ``duration`` (s), in the closest whole number of steps."""
        self.step(max(1, int(round(duration / self.dt))))

    def solve_steady(
        self, power=None, max_lattice_diffusivity: float = 5.0, block: int = 500, tol: float = 1e-9, max_blocks: int = 1000, verbose: bool = False
    ):
        r"""Steady state of the current source, marching in pseudo-time from the current temperature.

        The step is set so that the largest lattice diffusivity is ``max_lattice_diffusivity``, and the
        iteration stops when the largest change of the temperature over ``block`` steps drops below ``tol``
        times the largest temperature difference to the initial state of the call. Physical time and the time
        step of a transient are left unchanged.

        Returns
        -------
        np.ndarray
            The steady temperature, shape ``grid.shape``.
        """
        previous = (self.dt, self.time)
        if power is not None:
            self.set_power(power)
        self.set_time_step(max_lattice_diffusivity * self.dx**2 / self.diffusivity.max())
        start = self.temperature()
        scale = None
        converged = False
        for it in range(max_blocks):
            before = self.temperature()
            self.step(block)
            after = self.temperature()
            change = np.abs(after - before).max()
            scale = scale or max(np.abs(after - start).max(), 1e-300)
            if verbose:
                print(f"  block {it + 1:4d}: max change per block = {change:.3e}")
            if change < tol * scale:
                converged = True
                break
        if not converged:
            warnings.warn("The steady heat conduction did not converge")
        self.dt, self.time = previous
        if self.dt is not None:
            self.set_time_step(self.dt)
        return self.temperature()
