"""
Coupled multiphysics on top of the XLB steppers.

The steppers stay single-physics and stateless; this package adds

* modules (:class:`FlowModule`, :class:`ScalarModule`), each owning the state of one transported
  quantity and advancing it with an unchanged stepper;
* couplings (:class:`AdvectionCoupling`, :class:`BoussinesqCoupling`, :class:`FunctionCoupling`),
  each moving data from one module to another;
* :class:`CoupledSolver`, which steps the modules and applies the couplings in a fixed order.

A new transported quantity is a :class:`ScalarModule` with its own boundary conditions,
sources and reactions; a new interaction is a :class:`Coupling`. The flow solver is not
modified in either case.
"""

from xlb.multiphysics.modules import PhysicsModule, FlowModule, ScalarModule
from xlb.multiphysics.couplings import Coupling, FunctionCoupling, AdvectionCoupling, BoussinesqCoupling
from xlb.multiphysics.solver import CoupledSolver

__all__ = [
    "PhysicsModule",
    "FlowModule",
    "ScalarModule",
    "Coupling",
    "FunctionCoupling",
    "AdvectionCoupling",
    "BoussinesqCoupling",
    "CoupledSolver",
]
