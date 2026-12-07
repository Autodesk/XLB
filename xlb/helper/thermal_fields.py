"""
Backward-compatible names of the scalar-transport field helpers.

The helpers are not specific to the temperature and live in :mod:`xlb.helper.scalar_fields`.
"""

from xlb.helper.scalar_fields import create_scalar_fields, omega_from_diffusivity, diffusivity_from_omega

create_thermal_fields = create_scalar_fields

__all__ = ["create_thermal_fields", "omega_from_diffusivity", "diffusivity_from_omega"]
