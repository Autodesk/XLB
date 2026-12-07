"""
Time integration of coupled physics modules.
"""


class CoupledSolver:
    """Advance a set of physics modules and the couplings between them.

    Every step advances the modules in the order given; right after a module has stepped, the
    couplings whose source it is are applied, in the order given. For a flow advecting a
    buoyant scalar::

        solver = CoupledSolver(
            modules=[flow, thermal],
            couplings=[AdvectionCoupling(flow, thermal), BoussinesqCoupling(thermal, flow, buoyancy)],
        )

    a step is: flow step under the current force, flow velocity to the scalar, scalar step,
    new force from the scalar. Dropping the Boussinesq coupling gives the one-way (passive
    scalar) problem, and a single module with no couplings is a plain single-physics run.

    Parameters
    ----------
    modules : list of PhysicsModule
        Modules in stepping order. Names must be unique.
    couplings : list of Coupling, optional
        Couplings between the modules.
    initialize : bool, optional (Default = True)
        Apply every coupling once before the first step, so that the inputs of each module
        (advecting velocity, force, ...) are consistent with the initial state.
    """

    def __init__(self, modules, couplings=(), initialize=True):
        self.modules = list(modules)
        self.couplings = list(couplings)

        names = [module.name for module in self.modules]
        if len(set(names)) != len(names):
            raise ValueError(f"Module names must be unique, got {names}")
        for module in self.modules[1:]:
            if tuple(module.grid.shape) != tuple(self.modules[0].grid.shape):
                raise ValueError(f"Module {module.name!r} lives on a grid of a different shape")
        for coupling in self.couplings:
            for module in (coupling.source, coupling.target):
                if not any(module is m for m in self.modules):
                    raise ValueError(f"{coupling} refers to module {module.name!r}, which is not part of the solver")

        self._couplings_after = [[c for c in self.couplings if c.source is module] for module in self.modules]
        self.timestep = 0
        if initialize:
            self.initialize()

    def __getitem__(self, name):
        for module in self.modules:
            if module.name == name:
                return module
        raise KeyError(name)

    def initialize(self):
        """Apply every coupling once, in stepping order, without advancing any module."""
        for couplings in self._couplings_after:
            for coupling in couplings:
                coupling.apply(self.timestep)

    def step(self):
        """Advance every module by one time step."""
        for module, couplings in zip(self.modules, self._couplings_after):
            module.step(self.timestep)
            for coupling in couplings:
                coupling.apply(self.timestep)
        self.timestep += 1

    def run(self, num_steps, callback=None, interval=None):
        """Advance by *num_steps* steps.

        Parameters
        ----------
        num_steps : int
        callback : callable, optional
            Called as ``callback(timestep)`` with the index of the step just completed, every
            *interval* steps (``timestep % interval == 0``) and after the last step.
        interval : int, optional
            Callback interval; without it the callback is only called after the last step.
        """
        for n in range(num_steps):
            timestep = self.timestep
            self.step()
            if callback is not None and ((interval and timestep % interval == 0) or n == num_steps - 1):
                callback(timestep)
