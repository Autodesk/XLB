"""
Mixed convection in a 2D cavity with Boussinesq buoyancy (two-way coupling).

Script version of examples/tutorials/06_buoyant_cavity.ipynb that runs on both the JAX and
the Warp backends. The left wall is hot, the right wall cold, the top and bottom walls are
insulated; both side walls move upwards, and the temperature feeds back on the flow through
the Boussinesq body force

    F = b * (T - T_ref)

with b the buoyancy vector (pointing up). The problem is assembled from the multiphysics
building blocks:

  - a FlowModule (D2Q9) and a ScalarModule (D2Q5), each with its own boundary conditions;
  - an AdvectionCoupling, which hands the physical flow velocity (minus half the force, see
    ForceCorrectedVelocity) to the temperature after every flow step;
  - a BoussinesqCoupling, which turns the new temperature into the force of the next flow step.

The CoupledSolver steps the flow, applies the advection coupling, steps the temperature and
applies the Boussinesq coupling. On Warp every field stays on the device.
"""

import xlb
import xlb.velocity_set
from xlb.compute_backend import ComputeBackend
from xlb.precision_policy import PrecisionPolicy
from xlb.grid import grid_factory
from xlb.operator.stepper import IncompressibleNavierStokesStepper, ScalarTransportStepper
from xlb.operator.boundary_condition import EquilibriumBC, HalfwayBounceBackBC, ScalarDirichletBC, ScalarNeumannBC
from xlb.multiphysics import FlowModule, ScalarModule, AdvectionCoupling, BoussinesqCoupling, CoupledSolver
from xlb.physics.thermal import mixed_convection, wall_nusselt
from xlb.utils import save_fields_vtk, save_image
import matplotlib.pyplot as plt
import numpy as np


class BuoyantCavity2D:
    def __init__(self, reynolds, prandtl, richardson, wall_vel, grid_shape, compute_backend, precision_policy):
        self.flow_velocity_set = xlb.velocity_set.D2Q9(precision_policy=precision_policy, compute_backend=compute_backend)
        xlb.init(
            velocity_set=self.flow_velocity_set,
            default_backend=compute_backend,
            default_precision_policy=precision_policy,
        )

        # A scalar in 2D needs only the five-velocity stencil
        self.thermal_velocity_set = xlb.velocity_set.D2Q5(precision_policy=precision_policy, compute_backend=compute_backend)

        self.grid_shape = grid_shape
        self.compute_backend = compute_backend
        self.precision_policy = precision_policy
        self.wall_vel = wall_vel
        self.richardson = richardson
        self.reynolds = reynolds
        self.t_hot, self.t_cold = 1.0, 0.0

        # Re sets the momentum diffusivity, Pe = Re * Pr the thermal one, and Ri = |b| * dT * L / U^2
        self.parameters = mixed_convection(reynolds, prandtl, richardson, wall_vel, grid_shape[0] - 1)
        self.omega_flow = self.parameters.omega_flow
        self.omega_thermal = self.parameters.omega_thermal(self.thermal_velocity_set)
        self.buoyancy = np.array([0.0, self.parameters.buoyancy])

        print(f"Re = {reynolds:g}, Pr = {prandtl:g}, Ri = {richardson:g}")
        print(f"omega_flow = {self.omega_flow:.4f}, omega_thermal = {self.omega_thermal:.4f}")

        self.grid = grid_factory(grid_shape, compute_backend=compute_backend)
        self._setup()

    def _setup(self):
        box = self.grid.bounding_box_indices()
        box_no_edge = self.grid.bounding_box_indices(remove_edges=True)

        # Flow: moving side walls, no-slip top and bottom (which own the corners). A zero
        # force_vector selects the forced collision; the force itself comes from the coupling.
        noslip = [box["bottom"][i] + box["top"][i] for i in range(self.flow_velocity_set.d)]
        flow_stepper = IncompressibleNavierStokesStepper(
            grid=self.grid,
            boundary_conditions=[
                HalfwayBounceBackBC(indices=noslip),
                EquilibriumBC(rho=1.0, u=(0.0, self.wall_vel), indices=box_no_edge["left"]),
                EquilibriumBC(rho=1.0, u=(0.0, self.wall_vel), indices=box_no_edge["right"]),
            ],
            collision_type="BGK",
            force_vector=np.zeros(self.flow_velocity_set.d),
        )
        self.flow = FlowModule(flow_stepper, omega=self.omega_flow)

        # Temperature: hot left, cold right, insulated top and bottom (the side walls own the corners)
        insulated = [box_no_edge["bottom"][i] + box_no_edge["top"][i] for i in range(self.thermal_velocity_set.d)]
        thermal_stepper = ScalarTransportStepper(
            grid=self.grid,
            boundary_conditions=[
                ScalarDirichletBC(value=self.t_hot, indices=box["left"]),
                ScalarDirichletBC(value=self.t_cold, indices=box["right"]),
                ScalarNeumannBC(flux=0.0, indices=insulated),
            ],
            velocity_set=self.thermal_velocity_set,
        )
        self.thermal = ScalarModule(thermal_stepper, omega=self.omega_thermal, phi_init=self.t_cold, name="temperature")

        self.solver = CoupledSolver(
            modules=[self.flow, self.thermal],
            couplings=[
                AdvectionCoupling(self.flow, self.thermal),
                BoussinesqCoupling(self.thermal, self.flow, buoyancy=self.buoyancy, reference_value=self.t_cold),
            ],
        )

    def run(self, num_steps, post_process_interval=1000):
        self.solver.run(num_steps, callback=self.post_process, interval=post_process_interval)

    def fields(self):
        """Advecting velocity and temperature of the last step, as NumPy arrays."""
        u, temperature = self.thermal.u, self.thermal.phi
        if self.compute_backend == ComputeBackend.WARP:
            # Warp fields carry a trailing z axis of size 1 in 2D
            return u.numpy()[..., 0], temperature.numpy()[0, ..., 0]
        return np.asarray(u), np.asarray(temperature)[0]

    def nusselt_number(self, temperature):
        """Average Nusselt number on the hot wall, normalized by the conduction solution."""
        delta_t = self.t_hot - self.t_cold
        return float(np.mean(wall_nusselt(temperature, "left", self.t_hot, delta_t, length=self.grid_shape[0], order=1)))

    def post_process(self, i):
        u, temperature = self.fields()
        u_magnitude = np.sqrt(u[0] ** 2 + u[1] ** 2)

        fields = {"u_x": u[0], "u_y": u[1], "u_magnitude": u_magnitude, "T": temperature}
        save_fields_vtk(fields, timestep=i, prefix="buoyant_cavity")
        save_image(temperature, timestep=i, prefix="buoyant_cavity_T")

        nusselt = self.nusselt_number(temperature)
        print(f"step {i:>7d}  T in [{temperature.min():.4f}, {temperature.max():.4f}]  u_max = {u_magnitude.max():.5f}  Nu = {nusselt:.4f}")

    def plot(self):
        u, temperature = self.fields()
        u_magnitude = np.sqrt(u[0] ** 2 + u[1] ** 2)
        x, y = np.arange(self.grid_shape[0]), np.arange(self.grid_shape[1])

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        im = axes[0].imshow(temperature.T, origin="lower", cmap="RdBu_r", vmin=self.t_cold, vmax=self.t_hot)
        axes[0].contour(temperature.T, levels=10, colors="k", linewidths=0.4)
        axes[0].set_title("Temperature (hot left, cold right)")
        fig.colorbar(im, ax=axes[0], label="T")

        im = axes[1].imshow(u_magnitude.T, origin="lower", cmap="viridis")
        axes[1].streamplot(x, y, u[0].T, u[1].T, color="w", density=1.0, linewidth=0.5)
        axes[1].set_title("Velocity magnitude")
        fig.colorbar(im, ax=axes[1], label="|u|")

        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        fig.suptitle(f"Re = {self.reynolds:g}, Ri = {self.richardson:g}")
        plt.tight_layout()
        plt.savefig("buoyant_cavity.png", dpi=150)
        print("wrote buoyant_cavity.png")


if __name__ == "__main__":
    grid_shape = (128, 128)
    compute_backend = ComputeBackend.JAX  # or ComputeBackend.WARP
    precision_policy = PrecisionPolicy.FP32FP32

    simulation = BuoyantCavity2D(
        reynolds=150.0,
        prandtl=0.71,
        richardson=5.0,
        wall_vel=0.05,
        grid_shape=grid_shape,
        compute_backend=compute_backend,
        precision_policy=precision_policy,
    )

    simulation.run(num_steps=50000, post_process_interval=5000)
    simulation.plot()
