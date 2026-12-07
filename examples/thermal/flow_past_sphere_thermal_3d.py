"""
Flow past a cold sphere in 3D, with the temperature advected by the flow (passive scalar).

This is the 3D counterpart of the tutorials/05_flow_past_square_thermal_2d.ipynb notebook,
combining the flow set-up of examples/cfd/flow_past_sphere_3d.py with a D3Q7 thermal
solver: warm fluid enters a channel at a parabolic inlet profile, meets a sphere held at a
fixed cold temperature, and carries a cold wake downstream.

Two solvers, two independent stencils. The flow keeps the default D3Q19 (or D3Q27); the
scalar uses D3Q7, the minimal 3D stencil that recovers the advection-diffusion equation --
see xlb/velocity_set/d3q7.py for why it has cs^2 = 1/4 rather than the 1/3 used everywhere
else in XLB, and why omega_from_diffusivity must be told that explicitly.

The coupling is one-way: a FlowModule and a ScalarModule are linked by an AdvectionCoupling,
so at every step the flow advances, its velocity is recovered and handed to the temperature,
and the temperature advances using that velocity. The scalar exerts no force back on the flow;
that is the Boussinesq stage (examples/thermal/buoyant_cavity_2d.py), not used here.

Boundary condition choices, and why they matter
------------------------------------------------
This case has an inlet AND an outlet, unlike a closed cavity, and getting the outlet and
the corner/edge assignment wrong is the single most common way to make this kind of
simulation diverge silently. Three rules, established and validated on the 2D version of
this exact case:

  1. The outlet must use ScalarOutflowBC, not ScalarNeumannBC. Bounce-back
     (ScalarNeumannBC) nulls the *total* normal flux, advective plus diffusive, which is
     the right adiabatic condition at a no-slip wall (u = 0) but reflects the outgoing
     scalar straight back into the domain wherever u . n != 0 -- exactly the situation at
     an outlet. See bc_scalar_outflow.py for the full derivation and the exact-answer test
     that demonstrates the difference (T staying at 1 vs. diverging to O(10-100)).
  2. Adiabatic walls must not own an edge/corner shared with the inlet or outlet. XLB
     flags a lattice direction as missing wherever nothing streams in from outside the
     domain; on the domain's end faces the streamwise direction is legitimately missing
     for that reason. A wall that also owns that edge bounces the streamwise direction
     back too, reflecting the domain's own through-flow. Walls are therefore built with
     `remove_edges=True`; the inlet and outlet take the full face.
  3. The flow's ExtrapolationOutflowBC does not leave a physically meaningful macroscopic
     velocity on the outlet face -- recovering u there gives a value close to zero
     regardless of the real flow speed one cell upstream, because those populations are
     extrapolation bookkeeping rather than a converged hydrodynamic state. The flow
     solver never reads that value back, so it never mattered before; the scalar solver
     does read it, and a near-zero velocity face looks to it like a stagnation wall
     sitting across the exit. The velocity is repaired (copied from the interior
     neighbour plane) by the transform of the AdvectionCoupling, before the temperature
     sees it.

Run directly to execute a short simulation and write periodic VTK/PNG snapshots.
"""

from typing import Any

import numpy as np
import jax.numpy as jnp
import warp as wp

import xlb
import xlb.velocity_set
from xlb.compute_backend import ComputeBackend
from xlb.precision_policy import PrecisionPolicy
from xlb.grid import grid_factory
from xlb.helper import omega_from_diffusivity
from xlb.operator.stepper import IncompressibleNavierStokesStepper, ScalarTransportStepper
from xlb.operator.boundary_condition import (
    HalfwayBounceBackBC,
    RegularizedBC,
    ExtrapolationOutflowBC,
    ScalarDirichletBC,
    ScalarOutflowBC,
    ScalarNeumannBC,
)
from xlb.operator.force.momentum_transfer import MomentumTransfer
from xlb.multiphysics import FlowModule, ScalarModule, AdvectionCoupling, CoupledSolver
from xlb.utils import save_fields_vtk, save_image


@wp.kernel
def copy_outlet_plane_warp(u: wp.array4d(dtype=Any)):
    # u[:, -1, :, :] = u[:, -2, :, :], launched over (d, ny, nz)
    d, j, k = wp.tid()
    nx = u.shape[1]
    u[d, nx - 1, j, k] = u[d, nx - 2, j, k]


class FlowPastSphereThermal3D:
    def __init__(
        self,
        reynolds,
        peclet,
        u_inlet,
        grid_shape,
        sphere_radius=None,
        compute_backend=ComputeBackend.JAX,
        precision_policy=PrecisionPolicy.FP64FP64,
    ):
        self.flow_velocity_set = xlb.velocity_set.D3Q19(precision_policy=precision_policy, compute_backend=compute_backend)
        xlb.init(
            velocity_set=self.flow_velocity_set,
            default_backend=compute_backend,
            default_precision_policy=precision_policy,
        )

        # The minimal 3D scalar stencil: seven velocities, cs^2 = 1/4 (not 1/3)
        self.thermal_velocity_set = xlb.velocity_set.D3Q7(precision_policy=precision_policy, compute_backend=compute_backend)

        self.grid_shape = grid_shape
        self.compute_backend = compute_backend
        self.precision_policy = precision_policy
        self.u_inlet = u_inlet
        self.sphere_radius = sphere_radius or grid_shape[1] // 12
        self.sphere_center = (grid_shape[0] // 6, grid_shape[1] // 2, grid_shape[2] // 2)

        clength = 2.0 * self.sphere_radius

        # Reynolds number sets the momentum diffusivity, Peclet number the thermal one
        viscosity = u_inlet * clength / reynolds
        self.omega_flow = 1.0 / (3.0 * viscosity + 0.5)

        self.diffusivity = u_inlet * clength / peclet
        # D3Q7 has cs^2 = 1/4: passing the velocity set (rather than relying on the
        # default 1/3) is what keeps this correct on the minimal 3D scalar stencil.
        self.omega_thermal = omega_from_diffusivity(self.diffusivity, cs2=self.thermal_velocity_set)

        print(f"Domain:      {grid_shape}")
        print(f"Sphere:      radius={self.sphere_radius}, center={self.sphere_center}")
        print(f"Re = {reynolds:g}, Pe = {peclet:g}, Pr = {viscosity / self.diffusivity:.3g}")
        print(f"omega_flow = {self.omega_flow:.4f}, omega_thermal = {self.omega_thermal:.4f}")

        cell_peclet = u_inlet / self.diffusivity
        print(f"Cell Peclet u*dx/alpha = {cell_peclet:.2f}", end="")
        if cell_peclet > 2.0:
            print(" (> ~2: expect some over/undershoot at the wake edges; this is a "
                  "resolution limit of the scheme, not a boundary-condition defect)")
        else:
            print(" (below the monotonicity limit)")

        self.grid = grid_factory(grid_shape, compute_backend=compute_backend)
        self._setup()

    # ------------------------------------------------------------------
    # Geometry and boundary indices
    # ------------------------------------------------------------------

    def _sphere_indices(self):
        cx, cy, cz = self.sphere_center
        x = np.arange(self.grid_shape[0])
        y = np.arange(self.grid_shape[1])
        z = np.arange(self.grid_shape[2])
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        mask = (X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2 < self.sphere_radius**2
        idx = np.where(mask)
        return [tuple(idx[i].tolist()) for i in range(self.flow_velocity_set.d)]

    def define_flow_boundary_indices(self):
        box = self.grid.bounding_box_indices()
        box_no_edge = self.grid.bounding_box_indices(remove_edges=True)
        inlet = box_no_edge["left"]
        outlet = box_no_edge["right"]
        walls = [box["bottom"][i] + box["top"][i] + box["front"][i] + box["back"][i] for i in range(self.flow_velocity_set.d)]
        walls = np.unique(np.array(walls), axis=-1).tolist()
        return inlet, outlet, walls

    def define_thermal_boundary_indices(self):
        box = self.grid.bounding_box_indices()
        box_no_edge = self.grid.bounding_box_indices(remove_edges=True)

        # Inlet and outlet take the FULL face (including its edges), and the adiabatic
        # walls use remove_edges=True, so a wall never owns a node where the streamwise
        # direction is the one legitimately missing (see module docstring, rule 2).
        thermal_inlet = box["left"]
        thermal_outlet = box["right"]
        thermal_walls = [
            box_no_edge["bottom"][i] + box_no_edge["top"][i] + box_no_edge["front"][i] + box_no_edge["back"][i]
            for i in range(self.thermal_velocity_set.d)
        ]
        thermal_walls = np.unique(np.array(thermal_walls), axis=-1).tolist()
        return thermal_inlet, thermal_outlet, thermal_walls

    # ------------------------------------------------------------------
    # Steppers
    # ------------------------------------------------------------------

    def _inlet_profile(self):
        ny, nz = self.grid_shape[1], self.grid_shape[2]
        H_y = float(ny - 1)
        H_z = float(nz - 1)
        u_max = self.u_inlet

        if self.compute_backend == ComputeBackend.JAX:

            def profile_jax():
                y = jnp.arange(ny)
                z = jnp.arange(nz)
                Y, Z = jnp.meshgrid(y, z, indexing="ij")
                y_center = Y - H_y / 2.0
                z_center = Z - H_z / 2.0
                r_squared = (2.0 * y_center / H_y) ** 2 + (2.0 * z_center / H_z) ** 2
                u_x = u_max * jnp.maximum(0.0, 1.0 - r_squared)
                return jnp.stack([u_x, jnp.zeros_like(u_x), jnp.zeros_like(u_x)])

            return profile_jax

        # On Warp the profile is a per-node function returning the normal velocity only
        wp_dtype = self.precision_policy.compute_precision.wp_dtype
        _H_y = wp_dtype(H_y)
        _H_z = wp_dtype(H_z)
        _u_max = wp_dtype(u_max)
        _two = wp_dtype(2.0)
        _u_normal_vec = wp.types.vector(length=1, dtype=wp_dtype)

        @wp.func
        def profile_warp(index: wp.vec3i):
            y_center = wp_dtype(index[1]) - _H_y / _two
            z_center = wp_dtype(index[2]) - _H_z / _two
            r_squared = (_two * y_center / _H_y) ** _two + (_two * z_center / _H_z) ** _two
            return _u_normal_vec(_u_max * wp.max(wp_dtype(0.0), wp_dtype(1.0) - r_squared))

        return profile_warp

    def _setup(self):
        inlet, outlet, walls = self.define_flow_boundary_indices()
        self.sphere = self._sphere_indices()

        flow_bcs = [
            HalfwayBounceBackBC(indices=walls),
            RegularizedBC("velocity", profile=self._inlet_profile(), indices=inlet),
            ExtrapolationOutflowBC(indices=outlet),
            HalfwayBounceBackBC(indices=self.sphere),
        ]
        self.bc_sphere = flow_bcs[-1]
        flow_stepper = IncompressibleNavierStokesStepper(
            grid=self.grid,
            boundary_conditions=flow_bcs,
            collision_type="BGK",
        )
        self.flow = FlowModule(flow_stepper, omega=self.omega_flow)

        thermal_inlet, thermal_outlet, thermal_walls = self.define_thermal_boundary_indices()
        thermal_bcs = [
            ScalarNeumannBC(flux=0.0, indices=thermal_walls),
            ScalarOutflowBC(indices=thermal_outlet),
            ScalarDirichletBC(value=1.0, indices=thermal_inlet),
            ScalarDirichletBC(value=0.0, indices=self.sphere),
        ]
        thermal_stepper = ScalarTransportStepper(
            grid=self.grid,
            boundary_conditions=thermal_bcs,
            velocity_set=self.thermal_velocity_set,
        )

        # The initial field must agree with the boundary conditions: the bulk starts at
        # the inlet temperature, but the sphere's own nodes start at ITS Dirichlet value
        # (0), or anti-bounce-back computes g = -g_pre[opp] on the very first step and
        # gives exactly T = -1 on every sphere node, a spike that then advects downstream.
        phi_init = np.ones((1, *self.grid_shape))
        phi_init[0, self.sphere[0], self.sphere[1], self.sphere[2]] = 0.0
        self.thermal = ScalarModule(thermal_stepper, omega=self.omega_thermal, phi_init=phi_init, name="temperature")

        # One-way coupling, with the outlet face of the velocity repaired on the way
        self.solver = CoupledSolver(
            modules=[self.flow, self.thermal],
            couplings=[AdvectionCoupling(self.flow, self.thermal, transform=self.sanitize_outlet_velocity)],
        )

        self.momentum_transfer = MomentumTransfer(self.bc_sphere, compute_backend=self.compute_backend)
        self.sphere_cross_section = np.pi * self.sphere_radius**2

    # ------------------------------------------------------------------
    # Time stepping
    # ------------------------------------------------------------------

    def sanitize_outlet_velocity(self, u):
        """Repair the velocity on the outlet face before handing it to the scalar solver.

        See the module docstring (rule 3): ExtrapolationOutflowBC leaves a macroscopic
        velocity close to zero on its own face, which the flow solver never reads back but
        which would otherwise look like a stagnation wall to the thermal solver.
        """
        if self.compute_backend == ComputeBackend.WARP:
            wp.launch(copy_outlet_plane_warp, inputs=[u], dim=(u.shape[0], u.shape[2], u.shape[3]), device=u.device)
            return u
        u = jnp.asarray(u)
        return u.at[:, -1, :, :].set(u[:, -2, :, :])

    def drag_lift_coefficients(self):
        force = self.momentum_transfer(self.flow.f_0, self.flow.f_1, self.flow.bc_mask, self.flow.missing_mask)
        cd = 2.0 * force[0] / (self.u_inlet**2 * self.sphere_cross_section)
        cl = 2.0 * force[2] / (self.u_inlet**2 * self.sphere_cross_section)
        return float(cd), float(cl)

    def run(self, num_steps, post_process_interval=500):
        self.solver.run(num_steps, callback=self.post_process, interval=post_process_interval)

    def fields(self):
        # The flow's own buffers, leaving the repaired advecting velocity alone
        rho, u = self.flow.macroscopic()
        temperature = self.thermal.phi
        if self.compute_backend == ComputeBackend.WARP:
            return rho.numpy()[0], u.numpy(), temperature.numpy()[0]
        return np.asarray(rho)[0], np.asarray(u), np.asarray(temperature)[0]

    def post_process(self, step):
        rho, u, temperature = self.fields()
        u_magnitude = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
        cd, cl = self.drag_lift_coefficients()

        fields = {
            "rho": rho,
            "u_x": u[0],
            "u_y": u[1],
            "u_z": u[2],
            "u_magnitude": u_magnitude,
            "T": temperature,
        }
        save_fields_vtk(fields, timestep=step, prefix="flow_past_sphere_thermal_3d")

        # save_image only accepts 2D (or 3D-vector-over-2D) fields, so slice at the
        # sphere's mid-plane rather than passing the full 3D volume
        mid_z = self.grid_shape[2] // 2
        save_image(temperature[:, :, mid_z], timestep=step, prefix="flow_past_sphere_thermal_3d_T")

        print(
            f"step {step:>7d}  Cd={cd:8.4f} Cl={cl:8.4f}  "
            f"T in [{temperature.min():.4f}, {temperature.max():.4f}]  u_max = {u_magnitude.max():.5f}"
        )


if __name__ == "__main__":
    grid_shape = (192, 64, 64)
    compute_backend = ComputeBackend.JAX  # or ComputeBackend.WARP
    precision_policy = PrecisionPolicy.FP64FP64

    simulation = FlowPastSphereThermal3D(
        reynolds=300.0,
        peclet=300.0,
        u_inlet=0.04,
        grid_shape=grid_shape,
        compute_backend=compute_backend,
        precision_policy=precision_policy,
    )

    simulation.run(num_steps=10000, post_process_interval=1000)
