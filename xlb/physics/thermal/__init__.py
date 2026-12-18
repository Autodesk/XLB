"""
Heat transfer with XLB.

The temperature is an advection-diffusion scalar (:class:`~xlb.multiphysics.ScalarModule`) on
its own stencil, advected by the flow (:class:`~xlb.multiphysics.AdvectionCoupling`) and, for
natural and mixed convection, driving it through the Boussinesq force
(:class:`~xlb.multiphysics.BoussinesqCoupling`). This package adds what is specific to the
temperature: the lattice parameters from the dimensionless groups, the wall Nusselt number, and heat
conduction in a heterogeneous solid with a volumetric source (:class:`HeatConductionSolver`).
"""

from xlb.physics.thermal.scaling import ConvectionParameters, mixed_convection, natural_convection
from xlb.physics.thermal.nusselt import wall_nusselt
from xlb.physics.thermal.conduction import HeatConductionSolver

__all__ = ["HeatConductionSolver", "ConvectionParameters", "mixed_convection", "natural_convection", "wall_nusselt"]
