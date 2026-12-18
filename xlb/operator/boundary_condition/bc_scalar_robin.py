"""
Robin boundary condition for a scalar field (anti-bounce-back with a local wall closure).

Prescribes a linear relation between the value of a transported scalar on the wall and its
normal gradient. It models the vacuum (Marshak) condition of neutron diffusion and the
convective (Newton) cooling of a heated wall.
"""

import jax.numpy as jnp
from jax import jit
import jax.lax as lax
from functools import partial
import warp as wp
from typing import Any

from xlb.velocity_set.velocity_set import VelocitySet
from xlb.precision_policy import PrecisionPolicy
from xlb.compute_backend import ComputeBackend
from xlb.operator.operator import Operator
from xlb.operator.boundary_condition.boundary_condition import (
    ImplementationStep,
    BoundaryCondition,
)
from xlb.operator.boundary_masker.mesh_voxelization_method import MeshVoxelizationMethod


class ScalarRobinBC(BoundaryCondition):
    r"""
    Anti-bounce-back boundary condition imposing a Robin relation on a transported scalar.

    The wall, located halfway between the boundary node and its exterior neighbour, satisfies

    .. math::
        \phi_w - \phi_{ext} = - d \, \partial_n \phi \big|_w,

    with :math:`n` the outward normal and :math:`d` the extrapolation distance in lattice units.
    Approximating the gradient over the half cell, :math:`\partial_n \phi \approx 2 (\phi_w - \phi_b)`,
    gives the wall value from the boundary-node value :math:`\phi_b`:

    .. math::
        \phi_w = \alpha \phi_b + (1 - \alpha) \phi_{ext}, \qquad \alpha = \frac{2 d}{1 + 2 d}.

    The missing populations are then reconstructed with the anti-bounce-back rule of
    :class:`~xlb.operator.boundary_condition.ScalarDirichletBC`::

        g[l] = -g_pre[opp[l]] + 2 * w[l] * phi_w

    The boundary-node value is closed locally, without any knowledge of the volumetric source
    :math:`S` of the node. With the source scheme of
    :class:`~xlb.operator.stepper.ScalarTransportStepper`, the zeroth moment of the
    populations after streaming is :math:`m_b = \phi_b - S/2`, while the zeroth moment of the
    post-collision populations of the previous step is :math:`p_b = \phi_b + S/2`. Their average

    .. math::
        \phi_b = \frac{1}{2} \left(m_b + p_b\right)

    is therefore free of the source defect in steady state, which keeps the steady solution a
    function of the TRT magic parameter only and independent of the lattice time step. Since
    :math:`m_b` contains the reconstructed populations, the closure is solved implicitly for
    :math:`\phi_b`. Closing with :math:`m_b` or :math:`p_b` alone leaves an error that grows with
    the lattice diffusivity and does not vanish under refinement.

    Limits: ``d = 0`` gives a Dirichlet wall at ``ambient_value``, and ``d -> inf`` a zero-gradient
    wall. For neutron diffusion with ``ambient_value = 0``, ``d = 2 D / dx`` is the Marshak vacuum
    condition and ``d = 2.1312 D / dx`` the extrapolated length of transport theory
    (:math:`0.7104 \lambda_{tr}`), with :math:`D` the physical diffusion coefficient. For heat
    transfer, ``d = k / (h dx)`` is a convective wall with heat transfer coefficient :math:`h`
    towards an ambient at ``ambient_value``.

    Note
    ----
    The half-cell gradient makes the condition first-order accurate in the grid spacing, while
    the bulk scheme and the Dirichlet limit are second order.

    Parameters
    ----------
    extrapolation_distance : float
        Extrapolation distance :math:`d \geq 0` in lattice units.
    ambient_value : float, optional (Default = 0.0)
        Exterior value :math:`\phi_{ext}`.
    """

    def __init__(
        self,
        extrapolation_distance: float,
        ambient_value: float = 0.0,
        velocity_set: VelocitySet = None,
        precision_policy: PrecisionPolicy = None,
        compute_backend: ComputeBackend = None,
        indices=None,
        mesh_vertices=None,
        voxelization_method: MeshVoxelizationMethod = None,
    ):
        assert extrapolation_distance >= 0.0, "The extrapolation distance must be non-negative"
        self.extrapolation_distance = extrapolation_distance
        self.ambient_value = ambient_value

        # wall weight alpha = 2 d / (1 + 2 d)
        self.alpha = 2.0 * extrapolation_distance / (1.0 + 2.0 * extrapolation_distance)

        # Call the parent constructor
        super().__init__(
            ImplementationStep.STREAMING,
            velocity_set,
            precision_policy,
            compute_backend,
            indices,
            mesh_vertices,
            voxelization_method,
        )

        # This BC needs padding for finding missing directions when imposed on a geometry that is in the domain interior
        self.needs_padding = True

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0))
    def jax_implementation(self, f_pre, f_post, bc_mask, missing_mask):
        boundary = bc_mask == self.id
        new_shape = (self.velocity_set.q,) + boundary.shape[1:]
        boundary = lax.broadcast_in_dim(boundary, new_shape, tuple(range(self.velocity_set.d + 1)))

        w = self.velocity_set.w.reshape((-1,) + (1,) * self.velocity_set.d)
        alpha = self.compute_dtype(self.alpha)
        ambient = self.compute_dtype(self.ambient_value)
        f_opp = f_pre[self.velocity_set.opp_indices]

        # m_b = known + sum_missing 2 w phi_w, p_b = sum f_pre, phi_b = (m_b + p_b) / 2 solved for phi_b
        known = jnp.sum(jnp.where(missing_mask, -f_opp, f_post), axis=0, keepdims=True)
        w_missing = jnp.sum(jnp.where(missing_mask, w, 0.0), axis=0, keepdims=True)
        p_b = jnp.sum(f_pre, axis=0, keepdims=True)
        phi_b = (0.5 * (known + p_b) + w_missing * (1.0 - alpha) * ambient) / (1.0 - w_missing * alpha)
        phi_w = alpha * phi_b + (1.0 - alpha) * ambient

        f_wall = -f_opp + 2.0 * w * phi_w
        return jnp.where(jnp.logical_and(missing_mask, boundary), f_wall, f_post)

    def _construct_warp(self):
        # Set local constants
        _opp_indices = self.velocity_set.opp_indices
        _w = self.velocity_set.w
        _alpha = self.compute_dtype(self.alpha)
        _ambient = self.compute_dtype(self.ambient_value)
        _half = self.compute_dtype(0.5)
        _one = self.compute_dtype(1.0)
        _two = self.compute_dtype(2.0)

        # Construct the functional for this BC
        @wp.func
        def functional(
            index: Any,
            timestep: Any,
            missing_mask: Any,
            f_0: Any,
            f_1: Any,
            f_pre: Any,
            f_post: Any,
        ):
            # m_b = known + sum_missing 2 w phi_w, p_b = sum f_pre, phi_b = (m_b + p_b) / 2 solved for phi_b
            known = self.compute_dtype(0.0)
            w_missing = self.compute_dtype(0.0)
            p_b = self.compute_dtype(0.0)
            for l in range(self.velocity_set.q):
                p_b += f_pre[l]
                if missing_mask[l] == wp.uint8(1):
                    known -= f_pre[_opp_indices[l]]
                    w_missing += _w[l]
                else:
                    known += f_post[l]
            phi_b = (_half * (known + p_b) + w_missing * (_one - _alpha) * _ambient) / (_one - w_missing * _alpha)
            phi_w = _alpha * phi_b + (_one - _alpha) * _ambient

            # Post-streaming values are only modified at missing directions
            _f = f_post
            for l in range(self.velocity_set.q):
                if missing_mask[l] == wp.uint8(1):
                    _f[l] = -f_pre[_opp_indices[l]] + _two * _w[l] * phi_w

            return _f

        kernel = self._construct_kernel(functional)

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, f_pre, f_post, bc_mask, missing_mask):
        # Launch the warp kernel
        wp.launch(
            self.warp_kernel,
            inputs=[f_pre, f_post, bc_mask, missing_mask],
            dim=f_pre.shape[1:],
        )
        return f_post

    def _construct_neon(self):
        functional, _ = self._construct_warp()
        return functional, None

    @Operator.register_backend(ComputeBackend.NEON)
    def neon_implementation(self, f_pre, f_post, bc_mask, missing_mask):
        # raise exception as this feature is not implemented yet
        raise NotImplementedError("This feature is not implemented in XLB with the NEON backend yet.")
