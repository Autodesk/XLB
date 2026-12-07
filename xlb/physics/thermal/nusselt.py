"""
Wall heat flux of a temperature field, as a Nusselt number.
"""

import numpy as np

# (axis, side) of each face, with the names of Grid.bounding_box_indices
_FACES = {
    2: {"left": (0, 0), "right": (0, -1), "bottom": (1, 0), "top": (1, -1)},
    3: {"left": (0, 0), "right": (0, -1), "front": (1, 0), "back": (1, -1), "bottom": (2, 0), "top": (2, -1)},
}


def wall_nusselt(temperature, wall, wall_temperature, delta_t, length, order=2):
    r"""Local Nusselt number on a halfway (bounce-back) wall.

    The wall sits half a cell outside the first node, so the nodes next to it are at the
    distances 1/2 and 3/2. The normal gradient into the fluid is estimated from the wall value
    :math:`T_w` and the first one or two nodes,

    .. math::
        \text{order 1: } \partial_n T = \frac{T_0 - T_w}{1/2}, \qquad
        \text{order 2: } \partial_n T = \frac{9 T_0 - T_1 - 8 T_w}{3},

    and :math:`Nu = -\partial_n T \, L / \Delta T`, positive when heat flows from the wall into
    the fluid.

    Parameters
    ----------
    temperature : array
        Temperature of shape ``(nx, ny)`` or ``(nx, ny, nz)`` (NumPy layout, no cardinality axis).
    wall : str
        Face of the domain, named as in :meth:`~xlb.grid.Grid.bounding_box_indices`.
    wall_temperature : float
        Temperature imposed on the wall.
    delta_t : float
        Reference temperature difference.
    length : float
        Reference length in lattice units (e.g. the number of cells between halfway walls).
    order : int, optional (Default = 2)
        Order of the one-sided gradient, 1 or 2.

    Returns
    -------
    numpy.ndarray
        Local Nusselt number along the wall, of shape ``temperature.shape`` without the
        wall-normal axis. Its mean is the average Nusselt number.
    """
    temperature = np.asarray(temperature)
    axis, side = _FACES[temperature.ndim][wall]
    first = np.take(temperature, 0 if side == 0 else -1, axis=axis)
    if order == 1:
        gradient = (first - wall_temperature) / 0.5
    elif order == 2:
        second = np.take(temperature, 1 if side == 0 else -2, axis=axis)
        gradient = (9.0 * first - second - 8.0 * wall_temperature) / 3.0
    else:
        raise ValueError("order must be 1 or 2")
    return -gradient * length / delta_t
