"""
Two-relaxation-time (TRT) collision operator.
"""

import jax.numpy as jnp
from jax import jit
import warp as wp
from typing import Any

from xlb.compute_backend import ComputeBackend
from xlb.operator.collision.collision import Collision
from xlb.operator import Operator
from functools import partial


class TRT(Collision):
    r"""Two-relaxation-time collision operator (Ginzburg).

    The non-equilibrium populations are split into their symmetric and antisymmetric parts
    with respect to the lattice directions,

    .. math::
        f^{\pm}_l = \frac{1}{2} \left(f_l \pm f_{\bar{l}}\right),

    where :math:`\bar{l}` is the direction opposite to :math:`l`, and each part is relaxed with
    its own rate::

        f_out = f - omega_plus * (f+ - feq+) - omega_minus * (f- - feq-)

    Even-order moments relax with ``omega_plus`` and odd-order moments with ``omega_minus``.
    For the advection-diffusion equation the diffusivity is set by ``omega_minus``, through
    :math:`D = c_s^2 (1/\omega^- - 1/2)`, and the free rate is fixed through the magic parameter
    :math:`\Lambda = (1/\omega^+ - 1/2)(1/\omega^- - 1/2)`, see :func:`trt_omega_plus`.
    With ``omega_plus == omega_minus`` the operator reduces to :class:`BGK`.

    Supports JAX and Warp backends.

    References
    ----------
    I. Ginzburg, Equilibrium-type and link-type lattice Boltzmann models for generic advection and
    anisotropic-dispersion equation, Advances in Water Resources 28 (2005) 1171-1195.
    """

    @Operator.register_backend(ComputeBackend.JAX)
    @partial(jit, static_argnums=(0,))
    def jax_implementation(self, f: jnp.ndarray, feq: jnp.ndarray, omega_plus, omega_minus):
        fneq = f - feq
        fneq_opp = fneq[self.velocity_set.opp_indices]
        fneq_plus = 0.5 * (fneq + fneq_opp)
        fneq_minus = 0.5 * (fneq - fneq_opp)
        fout = f - self.compute_dtype(omega_plus) * fneq_plus - self.compute_dtype(omega_minus) * fneq_minus
        return fout

    def _construct_warp(self):
        # Set local constants
        _opp_indices = self.velocity_set.opp_indices
        _f_vec = wp.types.vector(length=self.velocity_set.q, dtype=self.compute_dtype)
        _half = self.compute_dtype(0.5)

        # Construct the functional
        @wp.func
        def functional(f: Any, feq: Any, omega_plus: Any, omega_minus: Any):
            fout = _f_vec()
            for l in range(self.velocity_set.q):
                fneq = f[l] - feq[l]
                fneq_opp = f[_opp_indices[l]] - feq[_opp_indices[l]]
                fneq_plus = _half * (fneq + fneq_opp)
                fneq_minus = _half * (fneq - fneq_opp)
                fout[l] = f[l] - self.compute_dtype(omega_plus) * fneq_plus - self.compute_dtype(omega_minus) * fneq_minus
            return fout

        # Construct the warp kernel
        @wp.kernel
        def kernel(
            f: wp.array4d(dtype=Any),
            feq: wp.array4d(dtype=Any),
            fout: wp.array4d(dtype=Any),
            omega_plus: Any,
            omega_minus: Any,
        ):
            # Get the global index
            i, j, k = wp.tid()
            index = wp.vec3i(i, j, k)

            # Load needed values
            _f = _f_vec()
            _feq = _f_vec()
            for l in range(self.velocity_set.q):
                _f[l] = self.compute_dtype(f[l, index[0], index[1], index[2]])
                _feq[l] = self.compute_dtype(feq[l, index[0], index[1], index[2]])

            # Compute the collision
            _fout = functional(_f, _feq, omega_plus, omega_minus)

            # Write the result
            for l in range(self.velocity_set.q):
                fout[l, index[0], index[1], index[2]] = self.store_dtype(_fout[l])

        return functional, kernel

    @Operator.register_backend(ComputeBackend.WARP)
    def warp_implementation(self, f, feq, fout, omega_plus, omega_minus):
        wp.launch(
            self.warp_kernel,
            inputs=[f, feq, fout, self.compute_dtype(omega_plus), self.compute_dtype(omega_minus)],
            dim=f.shape[1:],
        )
        return fout


def trt_omega_plus(omega_minus, magic=0.25):
    r"""Even TRT rate that goes with a given odd rate for a magic parameter :math:`\Lambda`.

    .. math::
        \Lambda = \left(\frac{1}{\omega^+} - \frac{1}{2}\right)\left(\frac{1}{\omega^-} - \frac{1}{2}\right)

    Steady solutions of the TRT advection-diffusion scheme depend on the diffusivity and on
    :math:`\Lambda` only, so fixing :math:`\Lambda` makes them independent of the time step.
    ``magic = 1/4`` is the most stable choice, ``1/6`` cancels the fourth-order diffusion error
    and ``3/16`` places a bounce-back wall exactly halfway between nodes. Works on Python
    floats and on traced JAX values alike.
    """
    return 1.0 / (magic / (1.0 / omega_minus - 0.5) + 0.5)


def trt_rates_from_diffusivity(diffusivity, magic=0.25, cs2=1.0 / 3.0):
    r"""TRT relaxation rates of a scalar population for a given lattice diffusivity.

    The odd rate sets the diffusivity, :math:`D = c_s^2 (1/\omega^- - 1/2)`, and the even rate
    follows from the magic parameter, see :func:`trt_omega_plus`. Steady solutions depend on
    :math:`D` and :math:`\Lambda` only, so fixing :math:`\Lambda` makes them independent of the
    lattice time step.

    Parameters
    ----------
    diffusivity : float
        Diffusivity in lattice units, must be positive.
    magic : float, optional (Default = 0.25)
        Magic parameter :math:`\Lambda`.
    cs2 : float or VelocitySet, optional (Default = 1/3)
        Lattice speed of sound squared, or the velocity set to take it from. D3Q7 has
        :math:`c_s^2 = 1/4`, so pass the velocity set itself when unsure.

    Returns
    -------
    omega_plus, omega_minus : float
        Relaxation rates of the even and odd moments.
    """
    from xlb.helper import omega_from_diffusivity  # local import: xlb.helper imports the operators

    assert diffusivity > 0.0, "The TRT diffusivity must be positive"
    assert magic > 0.0, "The TRT magic parameter must be positive"

    omega_minus = omega_from_diffusivity(diffusivity, cs2)
    return trt_omega_plus(omega_minus, magic), omega_minus
