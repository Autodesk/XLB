"""
Scalar-transport stepper with the historical thermal interface.

:class:`ThermalStepper` is the :class:`~xlb.operator.stepper.ScalarTransportStepper` without a
reaction term, called as ``g_0, g_1 = stepper(g_0, g_1, u, source, bc_mask, missing_mask, omega,
timestep)``. New code should use :class:`ScalarTransportStepper` (which also returns the
macroscopic scalar) or the modules of :mod:`xlb.multiphysics`.
"""

from xlb.compute_backend import ComputeBackend
from xlb.operator import Operator
from xlb.operator.source import ScalarSource
from xlb.operator.stepper.scalar_transport_stepper import ScalarTransportStepper


class ThermalStepper(ScalarTransportStepper):
    """Scalar-transport (thermal) stepper with the two-output call signature.

    Solves ``d(phi)/dt + div(phi * u) = div(diffusivity * grad(phi)) + source`` with the same
    kernel as :class:`ScalarTransportStepper`. The scalar is recovered by the caller as the zeroth
    moment of the populations (:class:`~xlb.operator.macroscopic.ZeroMoment`).

    Parameters
    ----------
    grid : Grid
        Computational grid. Must be the same grid as the flow solver when coupling.
    boundary_conditions : list of BoundaryCondition
        Scalar boundary conditions, separate objects from the flow boundary conditions.
    velocity_set : VelocitySet, optional
        Stencil for the scalar populations. Defaults to ``DefaultConfig.velocity_set``.
    collision_type : str
        ``"BGK"`` (default) or ``"TRT"``.
    """

    _stores_phi = False

    def __init__(
        self,
        grid,
        boundary_conditions=[],
        velocity_set=None,
        collision_type="BGK",
    ):
        super().__init__(grid, boundary_conditions, velocity_set=velocity_set, collision_type=collision_type)
        self.source = ScalarSource(self.velocity_set, self.precision_policy, self.compute_backend)

    def prepare_aux_fields(self):
        """Allocate the advecting velocity and volumetric source fields.

        Both are zero-filled, which makes the stepper solve the pure heat equation out of
        the box. Fill the velocity field from the flow solver to enable advection, and the
        source field with ``q''' * dt / (rho * cp)`` to enable volumetric heating.

        Returns:
            Tuple of (u, source) fields, of cardinality d and 1 respectively.
        """
        u = self.grid.create_field(cardinality=self.velocity_set.d, dtype=self.precision_policy.store_precision)
        source = self.grid.create_field(cardinality=1, dtype=self.precision_policy.store_precision)
        return u, source

    @Operator.register_backend(ComputeBackend.JAX)
    def jax_implementation(self, g_0, g_1, u, source, bc_mask, missing_mask, omega, timestep):
        g_0, g_1, _ = self._jax_step(g_0, g_1, u, source, None, bc_mask, missing_mask, omega, timestep)
        return g_0, g_1

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, g_0, g_1, u, source, bc_mask, missing_mask, omega, timestep):
        self._launch_warp(g_0, g_1, u, source, None, None, bc_mask, missing_mask, omega, timestep)
        return g_0, g_1
