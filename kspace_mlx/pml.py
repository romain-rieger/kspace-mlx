"""Split-field perfectly matched layer (PML), multiplicative form.

``docs/formulation.md`` §3; Treeby & Cox, J. Biomed. Opt. 15(2) 2010
(PML as in Tabei, Mast & Waag 2002 and Berenger 1994).

Along one axis with ``N`` points, the absorption coefficient [1/s] is

    alpha(i) = pml_alpha (c_ref / d) (depth(i) / pml_size)^4

inside a layer of ``pml_size`` points at each end, and 0 elsewhere.
``depth`` is the distance, in grid points, from the last interior point:
1 ... pml_size on the regular grid. On the staggered grid (points shifted by
``+d/2``) the depths are 0.5 ... pml_size - 0.5 on the left layer and
1.5 ... pml_size + 0.5 on the right layer. The solver applies the factor
``exp(-alpha dt / 2)`` twice per update of each split field component:

    f_new = pml * (pml * f_old + dt * rhs).
"""

import numpy as np


def pml_profile(N, d, dt, c_ref, pml_size, pml_alpha, staggered, outer_only=False):
    """Multiplicative PML factor ``exp(-alpha dt / 2)`` along one axis (1D, length ``N``).

    ``pml_alpha`` is in nepers per grid point per unit of ``c_ref / d`` (k-Wave's
    ``PMLAlpha``, default 2); ``pml_size`` in grid points (k-Wave's ``PMLSize``).
    ``outer_only=True``: no layer at the low end (radial axis of the axisymmetric
    solver, k-Wave ``getPML(…, axisymmetric = true)``).
    """
    S = int(pml_size)
    shift = 0.5 if staggered else 0.0
    depth_left = np.arange(S, 0, -1) - shift  # S ... 1 (regular)
    depth_right = np.arange(1, S + 1) + shift  # 1 ... S (regular)
    alpha_max = pml_alpha * c_ref / d
    profile = np.ones(N)
    if S > 0:
        if not outer_only:
            profile[:S] = np.exp(-alpha_max * (depth_left / S) ** 4 * dt / 2)
        profile[N - S :] = np.exp(-alpha_max * (depth_right / S) ** 4 * dt / 2)
    return profile
