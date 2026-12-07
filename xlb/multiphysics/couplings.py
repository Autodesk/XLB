"""
Couplings between physics modules.

A coupling reads the outputs of its *source* module and writes the inputs of its *target*
module. A :class:`~xlb.multiphysics.CoupledSolver` applies it right after the source module
has stepped, so the target sees the source's newest state. One-way coupling is a single
coupling; two-way coupling is a pair of couplings in opposite directions (e.g.
:class:`AdvectionCoupling` and :class:`BoussinesqCoupling`).
"""

from xlb.compute_backend import ComputeBackend
from xlb.operator.force import BoussinesqForce
from xlb.multiphysics.modules import FlowModule, ScalarModule


class Coupling:
    """Base class of the couplings: transfers data from *source* to *target*.

    Subclasses implement :meth:`apply`, which is called once after every step of *source*
    and once when the solver is initialized.
    """

    def __init__(self, source, target):
        if tuple(source.grid.shape) != tuple(target.grid.shape):
            raise ValueError(f"Modules {source.name!r} and {target.name!r} live on grids of different shapes")
        if source.compute_backend != target.compute_backend:
            raise ValueError(f"Modules {source.name!r} and {target.name!r} use different compute backends")
        self.source = source
        self.target = target

    def apply(self, timestep):
        raise NotImplementedError("Subclasses must implement apply()")

    def __repr__(self):
        return f"{self.__class__.__name__}({self.source.name!r} -> {self.target.name!r})"


class FunctionCoupling(Coupling):
    """Coupling given by a function ``function(source, target, timestep)``.

    For couplings that have no dedicated class, e.g. a temperature-dependent source or
    property. On Warp the function should update the target's fields in place.
    """

    def __init__(self, source, target, function):
        super().__init__(source, target)
        self.function = function

    def apply(self, timestep):
        self.function(self.source, self.target, timestep)


class AdvectionCoupling(Coupling):
    """The flow velocity advects a scalar.

    The physical velocity of the last flow step (force-corrected, see
    :meth:`FlowModule.macroscopic`) becomes the advecting velocity of the scalar. On Warp it is
    recovered straight into the scalar's ``u`` field.

    Parameters
    ----------
    flow : FlowModule
    scalar : ScalarModule
    transform : callable, optional
        Function ``u -> u`` applied to the velocity before it is handed to the scalar, e.g. to
        repair the velocity on an outflow face. On Warp it must work in place and return its
        argument.
    """

    def __init__(self, flow, scalar, transform=None):
        if not isinstance(flow, FlowModule) or not isinstance(scalar, ScalarModule):
            raise TypeError("AdvectionCoupling couples a FlowModule to a ScalarModule")
        if flow.velocity_set.d != scalar.velocity_set.d:
            raise ValueError("The flow and the scalar must have the same number of dimensions")
        super().__init__(flow, scalar)
        self.transform = transform

    def apply(self, timestep):
        if self.source.compute_backend == ComputeBackend.WARP:
            _, u = self.source.macroscopic(u=self.target.u)
        else:
            _, u = self.source.macroscopic()
        if self.transform is not None:
            u = self.transform(u)
        self.target.u = u


class BoussinesqCoupling(Coupling):
    r"""A scalar drives the flow through the Boussinesq buoyancy force.

    .. math::
        \mathbf{F} = \mathbf{b} \, (\phi - \phi_{ref}), \qquad \mathbf{b} = -\beta \, \mathbf{g},

    see :class:`~xlb.operator.force.BoussinesqForce`. The force is rebuilt from the scalar of
    the last step and used by the next flow step. Together with :class:`AdvectionCoupling` it
    closes the two-way coupling of natural and mixed convection; the scalar may equally be a
    concentration (solutal convection).

    Parameters
    ----------
    scalar : ScalarModule
    flow : FlowModule
        Its stepper must be built with ``force_vector`` (e.g. ``np.zeros(d)``).
    buoyancy : array-like
        Buoyancy vector :math:`\mathbf{b}` of length ``d`` in lattice units, pointing where a
        parcel with :math:`\phi > \phi_{ref}` accelerates.
    reference_value : float, optional (Default = 0.0)
        Scalar :math:`\phi_{ref}` at which the force vanishes.
    """

    def __init__(self, scalar, flow, buoyancy, reference_value=0.0):
        if not isinstance(scalar, ScalarModule) or not isinstance(flow, FlowModule):
            raise TypeError("BoussinesqCoupling couples a ScalarModule to a FlowModule")
        if not flow.forced:
            raise ValueError(
                f"Module {flow.name!r} cannot receive a buoyancy force: build its IncompressibleNavierStokesStepper "
                f"with force_vector=np.zeros({flow.velocity_set.d}) to select the forced collision"
            )
        super().__init__(scalar, flow)
        self.force = BoussinesqForce(
            buoyancy=buoyancy,
            reference_value=reference_value,
            velocity_set=flow.velocity_set,
            precision_policy=flow.precision_policy,
            compute_backend=flow.compute_backend,
        )

    @property
    def buoyancy(self):
        return self.force.buoyancy

    @property
    def reference_value(self):
        return self.force.reference_value

    def apply(self, timestep):
        if self.target.compute_backend == ComputeBackend.WARP:
            self.target.force = self.force(self.source.phi, self.target.force_buffer())
        else:
            self.target.force = self.force(self.source.phi)
