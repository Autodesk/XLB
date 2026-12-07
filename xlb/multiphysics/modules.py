"""
Physics modules: the state of one transported quantity and its time step.

A module owns one set of populations (``f`` for the flow, ``g`` for a scalar), their boundary
masks and the input/output fields through which other modules talk to it. It is built around
an existing stepper, which it calls unchanged. Couplings (:mod:`xlb.multiphysics.couplings`)
read the outputs of one module and write the inputs of another, and a
:class:`~xlb.multiphysics.CoupledSolver` decides the order.

On Warp every field is allocated once and updated in place, so a coupled step never leaves
the device; on JAX the fields are replaced by new arrays at every step.
"""

import numpy as np
import warp as wp

from xlb.compute_backend import ComputeBackend
from xlb.operator.collision import ForcedCollision
from xlb.operator.force import ForceCorrectedVelocity
from xlb.operator.macroscopic import Macroscopic, ZeroMoment
from xlb.operator.stepper import ScalarTransportStepper, ThermalStepper


class PhysicsModule:
    """Base class of the modules advanced by a :class:`~xlb.multiphysics.CoupledSolver`.

    Parameters
    ----------
    stepper : Stepper
        Stepper that advances the populations of the module by one step.
    name : str
        Name of the module, used in error messages and by the solver.
    """

    def __init__(self, stepper, name):
        self.stepper = stepper
        self.name = name
        self.grid = stepper.grid
        self.velocity_set = stepper.velocity_set
        self.precision_policy = stepper.precision_policy
        self.compute_backend = stepper.compute_backend

    def step(self, timestep):
        """Advance the module by one time step."""
        raise NotImplementedError("Subclasses must implement step()")

    def _create_field(self, cardinality):
        return self.grid.create_field(cardinality=cardinality, dtype=self.precision_policy.store_precision)

    def _kernel_scalar(self, value):
        """A scalar argument in compute precision. Warp launches a Python float as float32."""
        if self.compute_backend == ComputeBackend.WARP and isinstance(value, (int, float)):
            return self.stepper.compute_dtype(value)
        return value

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name!r}, velocity_set={self.velocity_set.__class__.__name__})"


class FlowModule(PhysicsModule):
    """Incompressible flow advanced by an :class:`~xlb.operator.stepper.IncompressibleNavierStokesStepper`.

    The populations ``f_0`` are post-collision after every step. With a body force they carry
    the whole velocity increment of the step, so :meth:`macroscopic` returns the physical
    (mid-step) velocity ``u - F/2`` (see :class:`~xlb.operator.force.ForceCorrectedVelocity`).

    Parameters
    ----------
    stepper : IncompressibleNavierStokesStepper
        The flow stepper. For a force that changes at every step (e.g. Boussinesq buoyancy) it
        must be built with ``force_vector`` (a zero vector is enough), which selects the forced
        collision.
    omega : float
        Relaxation rate of the flow, ``1 / (3 nu + 1/2)``.
    initializer : Operator, optional
        Initializer of the populations, passed to ``stepper.prepare_fields``.
    name : str, optional (Default = "flow")

    Attributes
    ----------
    force : field or None
        Body force of the next step, set by a coupling. ``None`` uses the force given to the
        stepper at construction.
    applied_force : field or array or None
        Body force of the last step, the one contained in ``f_0``.
    """

    def __init__(self, stepper, omega, initializer=None, name="flow"):
        super().__init__(stepper, name)
        self.omega = omega
        self.f_0, self.f_1, self.bc_mask, self.missing_mask = stepper.prepare_fields(initializer)

        self.forced = isinstance(stepper.collision, ForcedCollision)
        self.force = None
        self.applied_force = self._as_force_field(stepper.collision.force_vector) if self.forced else None
        self._force_buffers = None

        self._macroscopic = Macroscopic(self.velocity_set, self.precision_policy, self.compute_backend)
        self._corrected_velocity = ForceCorrectedVelocity(self.velocity_set, self.precision_policy, self.compute_backend)
        self._rho = None
        self._u = None

    def _as_force_field(self, force_vector):
        """The force given at construction, as something ForceCorrectedVelocity accepts."""
        if self.compute_backend != ComputeBackend.WARP or isinstance(force_vector, wp.array):
            return force_vector
        field = self._create_field(self.velocity_set.d)
        force = np.asarray(force_vector, dtype=np.float64)
        if force.ndim == 1:
            force = np.broadcast_to(force.reshape((-1,) + (1,) * (len(field.shape) - 1)), field.shape)
        elif force.shape != field.shape:
            force = force[..., np.newaxis]
        return wp.array(np.ascontiguousarray(force), dtype=self.stepper.store_dtype, device=field.device)

    def force_buffer(self):
        """Writable Warp field for the force of the next step.

        It is never the field of the last step, so ``applied_force`` stays valid until the next
        step; two buffers alternate.
        """
        if self._force_buffers is None:
            self._force_buffers = (self._create_field(self.velocity_set.d), self._create_field(self.velocity_set.d))
        first, second = self._force_buffers
        return second if self.applied_force is first else first

    def step(self, timestep):
        omega = self._kernel_scalar(self.omega)
        if self.force is None:
            self.f_0, self.f_1 = self.stepper(self.f_0, self.f_1, self.bc_mask, self.missing_mask, omega, timestep)
        else:
            if not self.forced:
                raise ValueError(f"Module {self.name!r} received a force but its stepper was built without force_vector")
            self.f_0, self.f_1 = self.stepper(self.f_0, self.f_1, self.bc_mask, self.missing_mask, omega, timestep, self.force)
            self.applied_force = self.force
        self.f_0, self.f_1 = self.f_1, self.f_0

    def macroscopic(self, rho=None, u=None):
        """Density and physical velocity of the last step.

        On Warp the results are written into *rho* and *u* (internal fields if not given),
        which lets a coupling recover the velocity straight into another module's input.
        """
        if self.compute_backend == ComputeBackend.WARP:
            if rho is None:
                self._rho = self._create_field(1) if self._rho is None else self._rho
                rho = self._rho
            if u is None:
                self._u = self._create_field(self.velocity_set.d) if self._u is None else self._u
                u = self._u
            rho, u = self._macroscopic(self.f_0, rho, u)
        else:
            rho, u = self._macroscopic(self.f_0)
        if self.forced:
            u = self._corrected_velocity(u, self.applied_force)
        return rho, u


class ScalarModule(PhysicsModule):
    r"""Advection-diffusion-reaction scalar advanced by a :class:`~xlb.operator.stepper.ScalarTransportStepper`.

    .. math::
        \partial_t \phi + \nabla \cdot (\phi \mathbf{u}) = \nabla \cdot (D \nabla \phi) + R \phi + Q

    The inputs ``u``, ``source`` (:math:`Q`) and ``reaction`` (:math:`R`, only with a stepper built
    with ``reaction=True``) start at zero, and ``phi`` holds the scalar of the last step. All are
    fields of the grid and can be set by couplings or by the user between steps.

    Parameters
    ----------
    stepper : ScalarTransportStepper
        The scalar stepper.
    omega : float
        Relaxation rate that sets the diffusivity, see :func:`~xlb.helper.omega_from_diffusivity`.
    phi_init : float or field, optional (Default = 0.0)
        Initial scalar, passed to ``stepper.prepare_fields``.
    name : str, optional (Default = "scalar")
    """

    def __init__(self, stepper, omega, phi_init=0.0, name="scalar"):
        if not isinstance(stepper, ScalarTransportStepper) or isinstance(stepper, ThermalStepper):
            raise TypeError("ScalarModule needs a ScalarTransportStepper (ThermalStepper keeps the historical two-output call)")
        super().__init__(stepper, name)
        self.omega = omega
        self.g_0, self.g_1, self.bc_mask, self.missing_mask = stepper.prepare_fields(phi_init)
        self.u, self.source, self.reaction, self.phi = stepper.prepare_aux_fields()

        # phi is valid before the first step, so that couplings can be initialized from it
        zero_moment = ZeroMoment(self.velocity_set, self.precision_policy, self.compute_backend)
        if self.compute_backend == ComputeBackend.WARP:
            self.phi = zero_moment(self.g_0, self.phi)
        else:
            self.phi = self.precision_policy.cast_to_store_jax(zero_moment(self.g_0))

    def step(self, timestep):
        self.g_0, self.g_1, self.phi = self.stepper(
            self.g_0,
            self.g_1,
            self.u,
            self.source,
            self.bc_mask,
            self.missing_mask,
            self.omega,
            timestep,
            reaction=self.reaction,
            phi=self.phi,
        )
        self.g_0, self.g_1 = self.g_1, self.g_0
