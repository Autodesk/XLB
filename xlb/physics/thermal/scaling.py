"""
Lattice parameters of convection problems from their dimensionless groups.

The temperature difference is taken as the unit of the scalar, so the buoyancy magnitude
returned here multiplies :math:`(T - T_{ref})` directly (see
:class:`~xlb.multiphysics.BoussinesqCoupling`).
"""

from dataclasses import dataclass

import numpy as np

from xlb.helper.scalar_fields import omega_from_diffusivity


@dataclass(frozen=True)
class ConvectionParameters:
    """Lattice viscosity, thermal diffusivity and buoyancy magnitude :math:`|\\mathbf{b}| = g \\beta`."""

    viscosity: float
    diffusivity: float
    buoyancy: float

    @property
    def omega_flow(self):
        """Relaxation rate of the flow, for the Navier-Stokes stencils (:math:`c_s^2 = 1/3`)."""
        return 1.0 / (3.0 * self.viscosity + 0.5)

    def omega_thermal(self, cs2):
        """Relaxation rate of the temperature. Pass the scalar velocity set: D3Q7 has :math:`c_s^2 = 1/4`."""
        return omega_from_diffusivity(self.diffusivity, cs2=cs2)

    @property
    def prandtl(self):
        return self.viscosity / self.diffusivity


def mixed_convection(reynolds, prandtl, richardson, velocity, length):
    r"""Parameters of a mixed-convection problem driven by a velocity scale *U*.

    .. math::
        \nu = \frac{U L}{Re}, \qquad \alpha = \frac{U L}{Re \, Pr}, \qquad |\mathbf{b}| = Ri \frac{U^2}{L}.
    """
    return ConvectionParameters(
        viscosity=velocity * length / reynolds,
        diffusivity=velocity * length / (reynolds * prandtl),
        buoyancy=richardson * velocity**2 / length,
    )


def natural_convection(rayleigh, prandtl, length, free_fall_velocity=0.1):
    r"""Parameters of a natural-convection problem in the free-fall scaling.

    With :math:`U_{ff} = \sqrt{g \beta \Delta T L}` (a lattice velocity, small for a low Mach
    number) and :math:`\Delta T = 1`:

    .. math::
        \nu = U_{ff} L \sqrt{Pr / Ra}, \qquad \alpha = \frac{U_{ff} L}{\sqrt{Ra \, Pr}}, \qquad |\mathbf{b}| = \frac{U_{ff}^2}{L}.
    """
    return ConvectionParameters(
        viscosity=free_fall_velocity * length * float(np.sqrt(prandtl / rayleigh)),
        diffusivity=free_fall_velocity * length / float(np.sqrt(rayleigh * prandtl)),
        buoyancy=free_fall_velocity**2 / length,
    )
