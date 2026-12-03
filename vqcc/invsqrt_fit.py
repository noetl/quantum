"""Offline minimax fitter for the invsqrt piecewise polynomials.

Original to this repository. For one interval we fit, in the monomial basis,

    p(t) = b_0 + b_1 t + ... + b_d t^d        on  t in [0, t_max]

so that the *relative* error |p(t) - g(t)| / g(t) is minimal (equioscillating),
using a plain Remez exchange in float64.  The caller chooses ``g``; the
circuit uses g(t) = (M_top - W (t + 2^-w))^(-1/2), a completely monotone
function of t, so the minimax coefficients come out non-negative and the
hardware can use unsigned arithmetic only.
"""

from __future__ import annotations

import numpy as np


def remez_relative(g, degree: int, lo: float, hi: float, *, iterations: int = 14,
                   grid: int = 4001) -> np.ndarray:
    """Return monomial coefficients (b_0..b_d) minimising max |p-g|/g on [lo, hi]."""

    n = degree + 2
    k = np.arange(n)
    nodes = 0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(np.pi * k / (n - 1))
    xs = np.linspace(lo, hi, grid)
    gx = g(xs)
    coeffs = np.zeros(degree + 1)
    for _ in range(iterations):
        gn = g(nodes)
        # sum_j b_j t^j - (-1)^i E g = g   (weighted equioscillation)
        mat = np.empty((n, n))
        for j in range(degree + 1):
            mat[:, j] = nodes**j
        mat[:, degree + 1] = -((-1.0) ** k) * gn
        sol = np.linalg.solve(mat, gn)
        coeffs = sol[: degree + 1]
        err = (np.polyval(coeffs[::-1], xs) - gx) / gx
        # exchange: pick one extremum per sign run, keep alternation
        sign = np.sign(err)
        sign[sign == 0] = 1
        edges = np.flatnonzero(np.diff(sign) != 0) + 1
        runs = np.split(np.arange(grid), edges)
        picks = [r[np.argmax(np.abs(err[r]))] for r in runs]
        while len(picks) > n:
            # drop the smaller end extremum
            if abs(err[picks[0]]) < abs(err[picks[-1]]):
                picks.pop(0)
            else:
                picks.pop()
        if len(picks) < n:
            break
        new_nodes = xs[picks]
        if np.allclose(new_nodes, nodes, atol=1e-12):
            nodes = new_nodes
            break
        nodes = new_nodes
    return coeffs


def centre_constant(resid: np.ndarray, weight: np.ndarray) -> float:
    """The constant c minimising max |resid - c| * weight (weight > 0)."""

    lo, hi = float(resid.min()), float(resid.max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        up = np.max((resid - mid) * weight)
        dn = np.max((mid - resid) * weight)
        if up > dn:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
