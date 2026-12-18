"""
Single-resolution scalar-transport stepper (advection-diffusion-reaction).

Implements the full LBM step (stream, apply BCs, collide, add source) for a set of scalar
populations on a single-resolution grid. The scalar obeys

    d(phi)/dt + div(phi * u) = div(D * grad(phi)) + R * phi + Q

with an advecting velocity ``u``, a diffusivity ``D`` set by the relaxation rate, an optional
linear reaction coefficient ``R`` and an external source ``Q``, all given per node. This covers
the heat equation (``u = 0``), passive scalar advection-diffusion, volumetric heating, and
first-order decay or production. Supports pull streaming on JAX and a pull-only fused kernel on
Warp.
"""

from functools import partial

import numpy as np
import jax.numpy as jnp
from jax import jit
import warp as wp
from typing import Any

from xlb import DefaultConfig
from xlb.compute_backend import ComputeBackend
from xlb.operator import Operator
from xlb.operator.stream import Stream
from xlb.operator.collision import BGK, TRT, trt_omega_plus
from xlb.operator.equilibrium import LinearEquilibrium
from xlb.operator.macroscopic import ZeroMoment
from xlb.operator.stepper import Stepper
from xlb.operator.boundary_condition.boundary_condition import ImplementationStep
from xlb.operator.boundary_masker import IndicesBoundaryMasker
from xlb.helper import check_bc_overlaps
from xlb.helper.scalar_fields import create_scalar_fields
from xlb.cell_type import BC_SOLID


class ScalarTransportStepper(Stepper):
    r"""Single-resolution LBM stepper for an advection-diffusion-reaction scalar.

    The scalar solves

    .. math::
        \partial_t \phi + \nabla \cdot (\phi \mathbf{u}) = \nabla \cdot (D \nabla \phi) + R \phi + Q,

    with :math:`D = c_s^2 (1/\omega - 1/2)`, see :func:`~xlb.helper.omega_from_diffusivity`.

    The source is discretised at second order (Krüger et al., *The Lattice Boltzmann Method:
    Principles and Practice*, Springer, 2017, Ch. 8): the total source :math:`S = R \phi + Q` is
    expanded like the linear equilibrium, :math:`F_l = w_l S (1 + \mathbf{c}_l \cdot \mathbf{u} / c_s^2)`,
    and the scalar is :math:`\phi = \sum_l g_l + S / 2`. Because the equilibrium is linear in
    :math:`\phi`, the update with the factors :math:`(1 - \omega / 2)` on the source is
    algebraically identical to relaxing towards the equilibrium of the bare moment
    :math:`m = \sum_l g_l` and adding the full source::

        g_out = collide(g, geq(m, u)) + F(S, u)

    which is what the step does. The reaction is treated implicitly, which keeps the scheme local
    and exact for any :math:`R < 2`:

    .. math::
        \phi = \frac{m + Q / 2}{1 - R / 2}.

    Without source and reaction, :math:`\phi = m` and the step is the plain advection-diffusion
    update.

    The stepper carries its own populations (``g_0``, ``g_1``) and its own boundary masks, so it
    is independent of any flow solver. Coupling is explicit: the caller provides the advecting
    velocity *u*, the source *Q* and the reaction *R* as fields, and the stepper returns the
    macroscopic scalar :math:`\phi` of the step, which is what any other solver should read
    (see :mod:`xlb.multiphysics` for ready-made couplings).

    Parameters
    ----------
    grid : Grid
        Computational grid. Must be the same grid as the flow solver when coupling.
    boundary_conditions : list of BoundaryCondition
        Scalar boundary conditions (e.g. :class:`ScalarDirichletBC`, :class:`ScalarNeumannBC`,
        :class:`ScalarOutflowBC`). They must be separate objects from those of any other solver,
        since they carry their own registry ids and act on the scalar populations.
    velocity_set : VelocitySet, optional
        Stencil of the scalar populations. Defaults to ``DefaultConfig.velocity_set``; a reduced
        stencil such as ``D2Q5`` or ``D3Q7`` is cheaper and sufficient.
    collision_type : str
        ``"BGK"`` or ``"TRT"``. With TRT the relaxation rate passed to the step is the odd rate,
        which sets the diffusivity, and the even rate follows from *magic*.
    magic : float, optional (Default = 0.25)
        TRT magic parameter :math:`\Lambda`, see :func:`~xlb.operator.collision.trt_omega_plus`.
        Ignored by BGK.
    reaction : bool, optional (Default = False)
        Whether the step takes a reaction field :math:`R`. Without it the reaction term is
        compiled out.
    variable_relaxation : bool, optional (Default = False)
        If True, *omega* is a field of cardinality 1 (the rate that sets the diffusivity at
        every node) instead of a number, which allows a diffusivity that varies in space
        (e.g. the materials of a reactor core). With TRT the even rate follows node by node
        from *magic*. Solid nodes (``BC_SOLID``) are skipped.

    Notes
    -----
    Call signature::

        g_0, g_1, phi = stepper(g_0, g_1, u, source, bc_mask, missing_mask, omega, timestep,
                                reaction=None, phi=None)

    On Warp *phi* is an output field of cardinality 1 written in place (one is allocated by
    :meth:`prepare_aux_fields`); on JAX it is returned as a new array.
    """

    # Subclasses that keep the historical two-output call skip the store of phi on Warp
    _stores_phi = True

    def __init__(
        self,
        grid,
        boundary_conditions=[],
        velocity_set=None,
        collision_type="BGK",
        magic=0.25,
        reaction=False,
        variable_relaxation=False,
    ):
        if collision_type not in ("BGK", "TRT"):
            raise ValueError(f"Unsupported collision type for scalar transport: {collision_type}")
        self.collision_type = collision_type
        self.magic = float(magic)
        self.has_reaction = bool(reaction)
        self.variable_relaxation = bool(variable_relaxation)

        # Note: Stepper.__init__ is deliberately bypassed here. It forces the velocity set to
        # DefaultConfig.velocity_set, whereas the scalar populations usually live on a reduced
        # stencil (e.g. D2Q5) while the flow keeps the default one (e.g. D2Q9).
        self.grid = grid
        self.boundary_conditions = boundary_conditions
        velocity_set = velocity_set or DefaultConfig.velocity_set
        precision_policy = DefaultConfig.default_precision_policy
        compute_backend = DefaultConfig.default_backend

        # Boundary conditions are constructed before the stepper, so they default to
        # DefaultConfig.velocity_set, which is the *flow* stencil whenever two solvers are
        # coupled. They are re-bound to the scalar stencil before the kernel is built, since
        # the typed apply_bc resolves their functionals at declaration time.
        for bc in self.boundary_conditions:
            if bc.velocity_set is not velocity_set or bc.compute_backend != compute_backend:
                Operator.__init__(bc, velocity_set, precision_policy, compute_backend)

        # The operators are built first because the fused kernel refers to them
        if collision_type == "TRT":
            self.collision = TRT(velocity_set, precision_policy, compute_backend)
        else:
            self.collision = BGK(velocity_set, precision_policy, compute_backend)
        self.stream = Stream(velocity_set, precision_policy, compute_backend)
        self.equilibrium = LinearEquilibrium(velocity_set, precision_policy, compute_backend)
        self.zero_moment = ZeroMoment(velocity_set, precision_policy, compute_backend)

        self._phi_out = None
        Operator.__init__(self, velocity_set, precision_policy, compute_backend)

    def prepare_fields(self, phi_init=0.0):
        """Prepare the scalar populations and boundary masks required for the stepper.

        Args:
            phi_init: Initial scalar value. Either a scalar (uniform initialization) or a
                      field of cardinality 1 holding the initial scalar distribution. On
                      Warp, a NumPy or JAX array of shape ``(1, nx, ny[, nz])`` is accepted
                      too and copied to the device.

        Returns:
            Tuple of (g_0, g_1, bc_mask, missing_mask):
                - g_0: Initial scalar distribution functions
                - g_1: Copy of g_0 for double-buffering
                - bc_mask: Boundary condition mask indicating which BC applies to each node
                - missing_mask: Mask indicating which populations are missing at boundary nodes
        """
        _, g_0, g_1, missing_mask, bc_mask = create_scalar_fields(
            grid=self.grid, velocity_set=self.velocity_set, compute_backend=self.compute_backend, precision_policy=self.precision_policy
        )

        # The scalar boundary conditions provided by XLB are all local in the populations and
        # therefore need none of the auxiliary-data machinery of the Navier-Stokes stepper.
        for bc in self.boundary_conditions:
            if bc.needs_aux_init:
                raise ValueError(f"Boundary condition {bc.__class__.__name__} requires auxiliary data and is not supported for scalar transport")

        bc_mask, missing_mask = self._process_boundary_conditions(self.boundary_conditions, bc_mask, missing_mask)

        # Initialize the populations at equilibrium with a zero advecting velocity, which for
        # the linear scalar equilibrium is simply g[l] = w[l] * phi_init
        g_0 = self._initialize_eq(g_0, phi_init)

        if self.compute_backend == ComputeBackend.JAX:
            g_1 = g_0.copy()
        if self.compute_backend == ComputeBackend.WARP:
            wp.copy(g_1, g_0)

        return g_0, g_1, bc_mask, missing_mask

    def prepare_aux_fields(self):
        """Allocate the coefficient fields of the step and the output scalar.

        All are zero-filled, which makes the stepper solve the pure diffusion equation out of
        the box. Fill the velocity from the flow solver to enable advection, the source with
        ``q''' * dt / (rho * cp)`` (lattice units, per step) for volumetric heating, and the
        reaction with the per-step rate (negative for decay).

        Returns:
            Tuple of (u, source, reaction, phi) of cardinality d, 1, 1 and 1; *reaction* is
            ``None`` unless the stepper was built with ``reaction=True``.
        """
        store = self.precision_policy.store_precision
        u = self.grid.create_field(cardinality=self.velocity_set.d, dtype=store)
        source = self.grid.create_field(cardinality=1, dtype=store)
        reaction = self.grid.create_field(cardinality=1, dtype=store) if self.has_reaction else None
        phi = self.grid.create_field(cardinality=1, dtype=store)
        return u, source, reaction, phi

    def _initialize_eq(self, g_0, phi_init):
        """Initialize the scalar populations at rest equilibrium for the given scalar value."""
        if isinstance(phi_init, (int, float)):
            phi = self.grid.create_field(cardinality=1, fill_value=float(phi_init), dtype=self.precision_policy.compute_precision)
        elif self.compute_backend == ComputeBackend.WARP and not isinstance(phi_init, wp.array):
            # Accept NumPy/JAX fields of shape (1, nx, ny[, nz]) on Warp too, so the same
            # initial condition can be used on both backends
            phi = self.grid.create_field(cardinality=1, dtype=self.precision_policy.compute_precision)
            phi_np = np.asarray(phi_init, dtype=np.float64)
            if phi_np.shape == phi.shape[:-1]:
                phi_np = phi_np[..., np.newaxis]
            assert phi_np.shape == phi.shape, f"phi_init has shape {np.shape(phi_init)}, expected {phi.shape} or {phi.shape[:-1]}"
            phi = wp.array(np.ascontiguousarray(phi_np), dtype=self.compute_dtype, device=phi.device)
        else:
            phi = phi_init
        u = self.grid.create_field(cardinality=self.velocity_set.d, fill_value=0.0, dtype=self.precision_policy.compute_precision)

        if self.compute_backend == ComputeBackend.JAX:
            g_0 = self.equilibrium(phi, u)
        else:
            g_0 = self.equilibrium(phi, u, g_0)

        del u
        return g_0

    def _process_boundary_conditions(self, boundary_conditions, bc_mask, missing_mask):
        """Process boundary conditions and update boundary masks."""
        check_bc_overlaps(boundary_conditions, self.velocity_set.d, self.compute_backend)

        # The masker must use the scalar velocity set rather than the default one
        indices_masker = IndicesBoundaryMasker(
            velocity_set=self.velocity_set,
            precision_policy=self.precision_policy,
            compute_backend=self.compute_backend,
            grid=self.grid,
        )

        bc_with_indices = [bc for bc in boundary_conditions if bc.indices is not None]
        if len(bc_with_indices) != len(boundary_conditions):
            raise ValueError("Scalar boundary conditions must be specified with indices; mesh-based scalar BCs are not supported yet")

        if bc_with_indices:
            bc_mask, missing_mask = indices_masker(bc_with_indices, bc_mask, missing_mask)

        return bc_mask, missing_mask

    def relaxation_rates(self, omega):
        """Even and odd relaxation rates of the step for the rate *omega* that sets the diffusivity.

        With ``variable_relaxation`` *omega* is a field and so are the rates.
        """
        if self.collision_type == "TRT":
            return trt_omega_plus(omega, self.magic), omega
        return omega, omega

    def _check_reaction(self, reaction):
        if self.has_reaction and reaction is None:
            raise ValueError("This stepper was built with reaction=True and needs a reaction field")
        if not self.has_reaction and reaction is not None:
            raise ValueError("A reaction field requires the stepper to be built with reaction=True")

    @Operator.register_backend(ComputeBackend.JAX)
    def jax_implementation(self, g_0, g_1, u, source, bc_mask, missing_mask, omega, timestep, reaction=None, phi=None):
        """Perform a single advection-diffusion-reaction step; *phi* is ignored on JAX."""
        self._check_reaction(reaction)
        return self._jax_step(g_0, g_1, u, source, reaction, bc_mask, missing_mask, omega, timestep)

    @partial(jit, static_argnums=(0,))
    def _jax_step(self, g_0, g_1, u, source, reaction, bc_mask, missing_mask, omega, timestep):
        # Cast to compute precision
        g = self.precision_policy.cast_to_compute_jax(g_0)
        u = self.precision_policy.cast_to_compute_jax(u)
        source = self.precision_policy.cast_to_compute_jax(source)

        # Apply streaming
        g_post_stream = self.stream(g)

        # Apply boundary conditions
        for bc in self.boundary_conditions:
            if bc.implementation_step == ImplementationStep.STREAMING:
                g_post_stream = bc(
                    g,
                    g_post_stream,
                    bc_mask,
                    missing_mask,
                )

        # phi = (m + Q / 2) / (1 - R / 2), S = R phi + Q
        m = self.zero_moment(g_post_stream)
        if reaction is None:
            phi = m + 0.5 * source
            total_source = source
        else:
            reaction = self.precision_policy.cast_to_compute_jax(reaction)
            phi = (m + 0.5 * source) / (1.0 - 0.5 * reaction)
            total_source = reaction * phi + source

        # Relax towards the equilibrium of the bare moment and add the full source
        geq = self.equilibrium(m, u)
        omega_plus, omega_minus = self.relaxation_rates(omega)
        if self.collision_type == "TRT":
            g_post_collision = self.collision(g_post_stream, geq, omega_plus, omega_minus)
        else:
            g_post_collision = self.collision(g_post_stream, geq, omega_minus)
        g_post_collision = g_post_collision + self.equilibrium(total_source, u)

        # Apply collision type boundary conditions
        for bc in self.boundary_conditions:
            if bc.implementation_step == ImplementationStep.COLLISION:
                g_post_collision = bc(
                    g_post_stream,
                    g_post_collision,
                    bc_mask,
                    missing_mask,
                )

        # Solid nodes are skipped, as in the Warp kernel
        solid = bc_mask == BC_SOLID
        g_post_collision = jnp.where(solid, g, g_post_collision)
        phi = jnp.where(solid, 0.0, phi)

        # Copy back to store precision
        g_1 = self.precision_policy.cast_to_store_jax(g_post_collision)
        phi = self.precision_policy.cast_to_store_jax(phi)

        return g_0, g_1, phi

    def _construct_warp(self):
        # Set local constants
        _dtype = self.compute_dtype
        _g_vec = wp.types.vector(length=self.velocity_set.q, dtype=_dtype)
        _missing_mask_vec = wp.types.vector(length=self.velocity_set.q, dtype=wp.uint8)
        _u_vec = wp.types.vector(length=self.velocity_set.d, dtype=_dtype)
        _g_array = wp.array4d(dtype=self.store_dtype)
        _mask_array = wp.array4d(dtype=wp.uint8)
        _half = _dtype(0.5)
        _one = _dtype(1.0)
        _has_reaction = self.has_reaction
        _is_trt = self.collision_type == "TRT"
        _stores_phi = self._stores_phi
        _variable = self.variable_relaxation
        _magic = _dtype(self.magic)
        _omega_arg = _g_array if _variable else _dtype

        # apply_bc and the kernel are deliberately fully typed. Warp defers the wp.static
        # expressions of a generic (Any-typed) function until it is instantiated, and leaves
        # them out of the module hash; two steppers whose BCs (or collision, reaction and phi
        # options) differ would then share a hash and silently reuse each other's compiled
        # binary, in memory and in the on-disk kernel cache. Concrete types resolve the
        # statics at declaration time.
        # The BCs are chained in Python, each id and functional captured by a closure, which Warp hashes.
        # A loop over wp.static(self.boundary_conditions[i]) is resolved only at codegen and left out of
        # the kernel hash, so steppers with the same number of BCs would share a compiled kernel.
        @wp.func
        def apply_none(
            index: wp.vec3i,
            timestep: wp.int32,
            _boundary_id: wp.uint8,
            _missing_mask: _missing_mask_vec,
            g_0: _g_array,
            g_1: _g_array,
            g_pre: _g_vec,
            g_post: _g_vec,
        ):
            return g_post

        def chain(previous, bc):
            _id = wp.uint8(bc.id)
            _functional = bc.warp_functional

            @wp.func
            def apply(
                index: wp.vec3i,
                timestep: wp.int32,
                _boundary_id: wp.uint8,
                _missing_mask: _missing_mask_vec,
                g_0: _g_array,
                g_1: _g_array,
                g_pre: _g_vec,
                g_post: _g_vec,
            ):
                if _boundary_id == _id:
                    return _functional(index, timestep, _missing_mask, g_0, g_1, g_pre, g_post)
                return previous(index, timestep, _boundary_id, _missing_mask, g_0, g_1, g_pre, g_post)

            return apply

        apply_streaming, apply_collision = apply_none, apply_none
        for bc in self.boundary_conditions:
            if bc.implementation_step == ImplementationStep.STREAMING:
                apply_streaming = chain(apply_streaming, bc)
            elif bc.implementation_step == ImplementationStep.COLLISION:
                apply_collision = chain(apply_collision, bc)

        @wp.func
        def apply_bc(
            index: wp.vec3i,
            timestep: wp.int32,
            _boundary_id: wp.uint8,
            _missing_mask: _missing_mask_vec,
            g_0: _g_array,
            g_1: _g_array,
            g_pre: _g_vec,
            g_post: _g_vec,
            is_post_streaming: bool,
        ):
            if is_post_streaming:
                return apply_streaming(index, timestep, _boundary_id, _missing_mask, g_0, g_1, g_pre, g_post)
            return apply_collision(index, timestep, _boundary_id, _missing_mask, g_0, g_1, g_pre, g_post)

        @wp.func
        def get_thread_data(
            g0_buffer: _g_array,
            missing_mask: _mask_array,
            index: wp.vec3i,
        ):
            # Read thread data for populations
            _g0_thread = _g_vec()
            _missing_mask = _missing_mask_vec()
            for l in range(self.velocity_set.q):
                # q-sized vector of pre-streaming populations
                _g0_thread[l] = _dtype(g0_buffer[l, index[0], index[1], index[2]])
                _missing_mask[l] = missing_mask[l, index[0], index[1], index[2]]

            return _g0_thread, _missing_mask

        @wp.kernel
        def kernel(
            g_0: _g_array,
            g_1: _g_array,
            u: _g_array,
            source: _g_array,
            reaction: _g_array,
            phi: _g_array,
            bc_mask: _mask_array,
            missing_mask: _mask_array,
            omega_plus: _omega_arg,
            omega_minus: _omega_arg,
            timestep: wp.int32,
        ):
            i, j, k = wp.tid()
            index = wp.vec3i(i, j, k)

            _boundary_id = bc_mask[0, index[0], index[1], index[2]]
            if _boundary_id == wp.uint8(BC_SOLID):
                return

            # Apply streaming
            _g_post_stream = self.stream.warp_functional(g_0, index)

            _g0_thread, _missing_mask = get_thread_data(g_0, missing_mask, index)

            # Apply post-streaming boundary conditions
            _g_post_stream = apply_bc(index, timestep, _boundary_id, _missing_mask, g_0, g_1, _g0_thread, _g_post_stream, True)

            # Read the advecting velocity and the source
            _u = _u_vec()
            for d in range(self.velocity_set.d):
                _u[d] = _dtype(u[d, index[0], index[1], index[2]])
            _source = _dtype(source[0, index[0], index[1], index[2]])

            # phi = (m + Q / 2) / (1 - R / 2), S = R phi + Q
            _m = self.zero_moment.warp_functional(_g_post_stream)
            _phi = _m + _half * _source
            _total_source = _source
            if wp.static(_has_reaction):
                _reaction = _dtype(reaction[0, index[0], index[1], index[2]])
                _phi = (_m + _half * _source) / (_one - _half * _reaction)
                _total_source = _reaction * _phi + _source

            # Relax towards the equilibrium of the bare moment and add the full source
            _geq = self.equilibrium.warp_functional(_m, _u)
            _g_post_collision = _g_post_stream
            if wp.static(_variable):
                # the odd rate is read from the field and the even rate follows from the magic parameter
                _omega_odd = _dtype(omega_minus[0, index[0], index[1], index[2]])
                if wp.static(_is_trt):
                    _omega_even = _one / (_magic / (_one / _omega_odd - _half) + _half)
                    _g_post_collision = self.collision.warp_functional(_g_post_stream, _geq, _omega_even, _omega_odd)
                else:
                    _g_post_collision = self.collision.warp_functional(_g_post_stream, _geq, _omega_odd)
            else:
                if wp.static(_is_trt):
                    _g_post_collision = self.collision.warp_functional(_g_post_stream, _geq, omega_plus, omega_minus)
                else:
                    _g_post_collision = self.collision.warp_functional(_g_post_stream, _geq, omega_minus)
            _g_post_collision = _g_post_collision + self.equilibrium.warp_functional(_total_source, _u)

            # Apply post-collision boundary conditions
            _g_post_collision = apply_bc(index, timestep, _boundary_id, _missing_mask, g_0, g_1, _g_post_stream, _g_post_collision, False)

            # Store the result in g_1 and the macroscopic scalar in phi
            for l in range(self.velocity_set.q):
                g_1[l, index[0], index[1], index[2]] = self.store_dtype(_g_post_collision[l])
            if wp.static(_stores_phi):
                phi[0, index[0], index[1], index[2]] = self.store_dtype(_phi)

        return None, kernel

    def _launch_warp(self, g_0, g_1, u, source, reaction, phi, bc_mask, missing_mask, omega, timestep):
        if self.variable_relaxation:
            # the kernel reads the odd rate from the field and derives the even one
            omega_plus = omega_minus = omega
        else:
            omega_plus, omega_minus = self.relaxation_rates(omega)
            omega_plus, omega_minus = self.compute_dtype(omega_plus), self.compute_dtype(omega_minus)
        # The unused reaction and phi slots only need a field of the right type
        wp.launch(
            self.warp_kernel,
            inputs=[
                g_0,
                g_1,
                u,
                source,
                source if reaction is None else reaction,
                g_0 if phi is None else phi,
                bc_mask,
                missing_mask,
                omega_plus,
                omega_minus,
                timestep,
            ],
            dim=g_0.shape[1:],
            device=g_0.device,
        )

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, g_0, g_1, u, source, bc_mask, missing_mask, omega, timestep, reaction=None, phi=None):
        self._check_reaction(reaction)
        if phi is None:
            if self._phi_out is None:
                self._phi_out = self.grid.create_field(cardinality=1, dtype=self.precision_policy.store_precision)
            phi = self._phi_out
        self._launch_warp(g_0, g_1, u, source, reaction, phi, bc_mask, missing_mask, omega, timestep)
        return g_0, g_1, phi
