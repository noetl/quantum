"""Global per-group orthogonal column gauge for the dfthcsos two-body LCU norm.

For every group ``r`` the lowercase weights ``w[r]`` (``B x C``) and the native identity
offsets ``Woff[r]`` (``C``) may be rotated by one orthogonal ``C x C`` matrix ``Q_r``
(``w[r] -> w[r] @ Q_r``, ``Woff[r] -> Woff[r] @ Q_r``).  With ``X_rc = sum_b w[r,b,c] P_rb``
this leaves ``sum_c X_rc (x) X_rc`` and ``sum_c Woff[r,c] X_rc`` unchanged, hence the two-body
reconstruction, error_1/error_2, the one-body spectrum and E_gap (and so every angle word and
circuit) are gauge invariant; only the submitted ``W``/``H2_I`` and the norm change:

    Lambda_h2 = sum_r f_r(Q_r),   f_r(Q) = 0.25 * sum_c (sum_i |(M_r Q)[i, c]|)^2,
    M_r = [ w[r] ; Woff[r] + 1^T w[r] ]          ((B + 1) x C; the last row is H2_I[r]).

``global_gauge_polish`` minimises each ``f_r`` over the full orthogonal group (not only the
pairwise Jacobi rotations of ``dfthcsos_words.orthogonal_gauge_polish``): ``Q = Q_base expm(A)``
with ``A`` skew, L-BFGS on a smoothed ``|x| ~ sqrt(x^2 + eps^2)`` with ``eps`` annealed
towards zero, re-basing ``Q_base`` every few iterations, from the identity plus seeded random
orthogonal starts.  Groups are independent, so the best start is kept per group.

Credit: the per-group orthogonal column gauge of ``[w_r ; w_B,r]`` as a way to lower Lambda is a
published technique description by manwithacat / James Barlow (who credits the idea to Alex
Chilton and haideptry); this implementation is our own.

Deterministic: fixed seed, fixed group/start order, no threads of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize

FloatArray = npt.NDArray[np.float64]

DEFAULT_STARTS = 20  # headline table: 276.65 in ~150 s single-threaded on MS-A2
DEFAULT_EPS_SCHEDULE = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


@dataclass(frozen=True)
class GlobalGaugeFit:
    weights: FloatArray          # (R, B, C) rotated lowercase weights (float64)
    offsets: FloatArray          # (R, C) rotated native identity offsets (float64)
    lambda_h2: float             # Lambda_h2 of (weights, offsets)
    lambda_h2_input: float       # Lambda_h2 of the input
    improved: bool               # False: the input was returned unchanged (fallback)
    starts: int
    seed: int
    jacobi_sweeps: int
    group_start: tuple[int, ...] = field(default=())  # per group: winning start (-1 = input)
    reason: str = ""


def lambda_h2(weights: npt.ArrayLike, offsets: npt.ArrayLike) -> float:
    """``sum_{r,c} 0.25 (||w[r,:,c]||_1 + |Woff[r,c] + sum_b w[r,b,c]|)^2`` (float64)."""

    w = np.asarray(weights, dtype=np.float64)
    off = np.asarray(offsets, dtype=np.float64)
    if w.ndim != 3 or off.shape != (w.shape[0], w.shape[2]):
        raise ValueError("weights/offsets must have shapes (R, B, C)/(R, C)")
    terms = np.sum(np.abs(w), axis=1) + np.abs(off + np.sum(w, axis=1))
    return 0.25 * float(np.sum(terms * terms))


def group_matrix(w_r: npt.ArrayLike, off_r: npt.ArrayLike) -> FloatArray:
    """``M_r = [w_r ; Woff_r + 1^T w_r]``, the rows whose column 1-norms make up ``f_r``."""

    w_r = np.asarray(w_r, dtype=np.float64)
    off_r = np.asarray(off_r, dtype=np.float64)
    return np.vstack((w_r, (off_r + w_r.sum(axis=0))[None, :]))


def group_value(m: FloatArray, q: FloatArray) -> float:
    cols = np.sum(np.abs(m @ q), axis=0)
    return 0.25 * float(cols @ cols)


def _smoothed_value_grad_q(m: FloatArray, q: FloatArray, eps: float) -> tuple[float, FloatArray]:
    y = m @ q
    s = np.sqrt(y * y + eps * eps)
    cols = s.sum(axis=0)
    value = 0.25 * float(cols @ cols)
    grad_y = 0.5 * cols[None, :] * (y / s)
    return value, m.T @ grad_y


def random_orthogonal(c: int, rng: np.random.Generator) -> FloatArray:
    """Haar-distributed ``c x c`` orthogonal matrix (QR of a Gaussian with the sign fix)."""

    q, r = np.linalg.qr(rng.standard_normal((c, c)))
    return q * np.sign(np.where(np.diag(r) == 0.0, 1.0, np.diag(r)))[None, :]


def _polar(q: FloatArray) -> FloatArray:
    u, _, vt = np.linalg.svd(q)
    return u @ vt


def optimize_group(
    m: npt.ArrayLike,
    q0: npt.ArrayLike,
    *,
    eps_schedule: tuple[float, ...] = DEFAULT_EPS_SCHEDULE,
    rounds: int = 4,
    iters: int = 25,
) -> FloatArray:
    """Locally minimise ``f(Q) = 0.25 sum_c (sum_i |(M Q)_ic|)^2`` over orthogonal ``Q`` from ``q0``.

    ``Q = Q_base expm(A)`` with skew ``A`` (strict upper triangle as the variables); after each
    L-BFGS round of at most ``iters`` iterations ``Q_base`` absorbs ``expm(A)`` (re-orthonormalised
    by a polar step) and ``A`` restarts at zero.  ``|x|`` is smoothed as ``sqrt(x^2 + eps^2)``.
    """

    m = np.asarray(m, dtype=np.float64)
    q_base = _polar(np.asarray(q0, dtype=np.float64))
    c = q_base.shape[0]
    if c < 2:
        return q_base
    iu = np.triu_indices(c, 1)

    def skew(a: FloatArray) -> FloatArray:
        mat = np.zeros((c, c))
        mat[iu] = a
        return mat - mat.T

    for eps in eps_schedule:
        prev = None
        for _ in range(max(1, int(rounds))):
            base = q_base

            def fun(a: FloatArray, base: FloatArray = base, eps: float = eps):
                amat = skew(a)
                e = expm(amat)
                value, gq = _smoothed_value_grad_q(m, base @ e, eps)
                # d f(base expm(A)) / dA = L_expm(A^T, base^T G); A^T = -A for skew A.
                ga = expm_frechet(-amat, base.T @ gq, compute_expm=False)
                return value, ga[iu] - ga.T[iu]

            res = minimize(fun, np.zeros(iu[0].size), jac=True, method="L-BFGS-B",
                           options={"maxiter": int(iters), "gtol": 1e-12, "ftol": 1e-15})
            q_base = _polar(base @ expm(skew(res.x)))
            value = float(res.fun)
            if prev is not None and prev - value <= 1e-12 * max(1.0, abs(prev)):
                break
            prev = value
    return q_base


def global_gauge_polish(
    weights: npt.ArrayLike,
    offsets: npt.ArrayLike,
    *,
    starts: int = DEFAULT_STARTS,
    seed: int = 0,
    min_lambda_h2: float = 0.0,
    jacobi_sweeps: int = 2,
    eps_schedule: tuple[float, ...] = DEFAULT_EPS_SCHEDULE,
    rounds: int = 4,
    iters: int = 25,
) -> GlobalGaugeFit:
    """Lower ``Lambda_h2`` by one orthogonal column rotation per group.

    ``starts`` local searches per group: start 0 from the identity, start ``s >= 1`` from the
    Haar-random orthogonal matrix of ``np.random.default_rng([seed, r, s])``.  Per group the
    lowest exact ``f_r`` wins, the unrotated input included, so no group gets worse.  Then
    ``jacobi_sweeps`` exact (non-smoothed) pair sweeps of
    ``dfthcsos_words.orthogonal_gauge_polish`` finish the result (0 disables them).

    Never worse than the input: if the total is not strictly lower, or falls below
    ``min_lambda_h2`` (the official ``Lambda > 49`` margin), the input is returned unchanged
    with ``improved=False``.
    """

    w = np.array(weights, dtype=np.float64)
    off = np.array(offsets, dtype=np.float64)
    if w.ndim != 3 or off.shape != (w.shape[0], w.shape[2]):
        raise ValueError("weights/offsets must have shapes (R, B, C)/(R, C)")
    if not (np.isfinite(w).all() and np.isfinite(off).all()):
        raise ValueError("weights/offsets must be finite")
    starts = max(1, int(starts))
    seed = int(seed)
    before = lambda_h2(w, off)
    rot_w = w.copy()
    rot_off = off.copy()
    winners: list[int] = []
    c = w.shape[2]
    for r in range(w.shape[0]):
        m = group_matrix(w[r], off[r])
        best_q, best_value, best_start = np.eye(c), group_value(m, np.eye(c)), -1
        for s in range(starts):
            q0 = np.eye(c) if s == 0 else random_orthogonal(c, np.random.default_rng([seed, r, s]))
            q = optimize_group(m, q0, eps_schedule=eps_schedule, rounds=rounds, iters=iters)
            value = group_value(m, q)
            if value < best_value:
                best_q, best_value, best_start = q, value, s
        winners.append(best_start)
        if best_start >= 0:
            rot_w[r] = w[r] @ best_q
            rot_off[r] = off[r] @ best_q
    total = lambda_h2(rot_w, rot_off)
    minimum = max(0.0, float(min_lambda_h2))
    if jacobi_sweeps > 0:
        from vqcc.dfthcsos_words import orthogonal_gauge_polish

        jac = orthogonal_gauge_polish(rot_w, rot_off, min_lambda_h2=minimum,
                                      max_sweeps=int(jacobi_sweeps))
        jac_total = lambda_h2(jac.weights, jac.offsets)
        if jac_total < total:
            rot_w, rot_off, total = jac.weights, jac.offsets, jac_total

    common = dict(lambda_h2_input=before, starts=starts, seed=seed,
                  jacobi_sweeps=int(jacobi_sweeps), group_start=tuple(winners))
    if not total < before:
        return GlobalGaugeFit(weights=w, offsets=off, lambda_h2=before, improved=False,
                              reason="no improvement", **common)
    if total < minimum:
        return GlobalGaugeFit(weights=w, offsets=off, lambda_h2=before, improved=False,
                              reason=f"Lambda_h2 {total:.6f} below the floor {minimum:.6f}",
                              **common)
    return GlobalGaugeFit(weights=rot_w, offsets=rot_off, lambda_h2=total, improved=True,
                          **common)


__all__ = [
    "DEFAULT_STARTS",
    "GlobalGaugeFit",
    "global_gauge_polish",
    "group_matrix",
    "group_value",
    "lambda_h2",
    "optimize_group",
    "random_orthogonal",
]
