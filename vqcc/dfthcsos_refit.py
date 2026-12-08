"""Weight/offset refit of a dfthcsos angle-word table for ``lambda_eff`` (data-free core).

The two-body angle words stay fixed.  The free variables are the weights ``w`` (R, B, C) and
the native identity offsets ``Woff`` (R, C); the objective is the verifier's score factor

    lambda_eff = sqrt(E_gap (2 Lambda - E_gap))
    Lambda     = sum |eig h1'| + 1/4 sum_rc (sum_b |w_brc| + |Woff_rc + sum_b w_brc|)^2
    h1'        = h0 - sum_rc Woff_rc X_rc,   X_rc = sum_b w_brc u_rb u_rb^T
    E_gap      = gap_constant + sum |eig h1'| - tr h1' + 1/2 sum Woff^2

subject to ``error_2 = || sum_rc vec(X_rc) vec(X_rc)^T - M ||_F <= err2_target`` and
``E_gap >= egap_floor`` (quadratic penalties).  ``|x|`` is smoothed to ``sqrt(x^2 + eps^2)``
and ``eps`` shrinks over the stages; each stage is an L-BFGS-B run with a fixed iteration
budget, so the result does not depend on the machine's speed.  No random numbers are drawn
unless a start ``jitter`` is requested.

Symmetric matrices are held in packed form (lower triangle, off-diagonals times sqrt 2), so
the Frobenius inner product is a plain dot product.

There is no competition data in this module; callers pass the arrays.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from vqcc import dfthcsos_words as words_mod

#: variable scales of the optimiser (x = delta / scale) and the box on x
WEIGHT_SCALE, OFFSET_SCALE, BOX = 1e-3, 1e-2, 40.0
#: penalty weight of the E_gap floor (per Ha^2)
GAP_PENALTY = 1e5
#: the optimiser aims this far inside the requested limits (Ha), so the output satisfies them
ERR2_AIM, EGAP_AIM = 2e-6, 1e-4
#: eps of the |eigenvalue| smoothing relative to the weight smoothing
EIG_EPS_FACTOR = 30.0


@dataclass(frozen=True)
class Stage:
    mu: float  # error_2 penalty weight (per Ha^2)
    eps: float  # smoothing of |.|
    iterations: int  # L-BFGS-B iteration budget


def parse_stages(text: str) -> tuple[Stage, ...]:
    """``"mu:eps:iterations,..."`` -> stages."""

    stages = []
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) != 3:
            raise ValueError(f"stage {item!r} is not mu:eps:iterations")
        mu, eps, iterations = float(parts[0]), float(parts[1]), int(parts[2])
        if not (np.isfinite(mu) and mu > 0 and np.isfinite(eps) and eps > 0 and iterations > 0):
            raise ValueError(f"stage {item!r} needs mu > 0, eps > 0 and iterations > 0")
        stages.append(Stage(mu, eps, iterations))
    return tuple(stages)


@dataclass(frozen=True)
class Problem:
    atoms: np.ndarray  # (R, B, P) packed u u^T
    target: np.ndarray  # (P, P) packed two-body target
    h0: np.ndarray  # (N, N) h1' at zero offsets
    gap_constant: float
    tril: tuple[np.ndarray, np.ndarray]
    scale: np.ndarray  # (P,) 1 on the diagonal, sqrt 2 off it

    def pack(self, matrix: np.ndarray) -> np.ndarray:
        return matrix[..., self.tril[0], self.tril[1]] * self.scale

    def unpack(self, packed: np.ndarray) -> np.ndarray:
        out = np.zeros_like(self.h0)
        out[self.tril] = packed / self.scale
        return out + out.T - np.diag(np.diag(out))


def build_problem(vectors, tei, shift, h1_thc, beta_1: float, electrons: int, ecore: float,
                  energy_upper: float) -> Problem:
    """``vectors`` (R, B, N) decoded two-body vectors; the rest are the verifier's reference."""

    u = np.asarray(vectors, dtype=np.float64)
    u = u / np.linalg.norm(u, axis=2, keepdims=True)
    n = u.shape[2]
    tril = np.tril_indices(n)
    scale = np.where(tril[0] == tril[1], 1.0, np.sqrt(2.0))
    atoms = u[..., tril[0]] * u[..., tril[1]] * scale
    s = np.asarray(shift, dtype=np.float64)
    full = np.array(tei, dtype=np.float64)
    d = np.arange(n)
    full[:, :, d, d] += 0.5 * s[:, :, None]
    full[d, d, :, :] += 0.5 * s[None, :, :]
    target = full[tril][:, tril[0], tril[1]] * np.outer(scale, scale)
    target = 0.5 * (target + target.T)
    h0 = np.asarray(h1_thc, dtype=np.float64) - 0.5 * electrons * s + float(beta_1) * np.eye(n)
    h0 = 0.5 * (h0 + h0.T)
    gap_constant = float(energy_upper) - float(ecore) + electrons * float(beta_1)
    return Problem(atoms, target, h0, gap_constant, tril, scale)


def _factors(problem: Problem, w: np.ndarray) -> np.ndarray:
    return np.concatenate([w[r].T @ problem.atoms[r] for r in range(w.shape[0])])  # (RC, P)


def _error2(problem: Problem, x: np.ndarray, x_target: np.ndarray) -> tuple[float, np.ndarray]:
    """``|| X^T X - M ||_F`` through the small Gram matrix; ``x_target = X M``."""

    gram = x @ x.T
    square = (np.sum(gram * gram) - 2.0 * np.sum(x_target * x)
              + np.sum(problem.target * problem.target))
    return float(np.sqrt(max(square, 0.0))), gram


def metrics(problem: Problem, w, offsets) -> dict[str, float]:
    """Exact (unsmoothed) ``Lambda``, ``E_gap``, ``lambda_eff`` and ``error_2``."""

    w = np.asarray(w, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    x = _factors(problem, w)
    eig = np.linalg.eigvalsh(problem.h0 - problem.unpack(offsets.ravel() @ x))
    l1 = float(np.sum(np.abs(eig)))
    column = np.abs(w).sum(axis=1) + np.abs(offsets + w.sum(axis=1))
    total = l1 + 0.25 * float(np.sum(column * column))
    gap = problem.gap_constant + l1 - float(eig.sum()) + 0.5 * float(np.sum(offsets * offsets))
    error, _ = _error2(problem, x, x @ problem.target)
    return {"Lambda": total, "E_gap": gap, "error_2": error,
            "lambda_eff": float(np.sqrt(max(gap * (2.0 * total - gap), 0.0)))}


def value_and_gradient(problem: Problem, w: np.ndarray, offsets: np.ndarray, *, mu: float,
                       eps: float, err2_target: float, egap_floor: float):
    """Smoothed objective with penalties: ``(value, d/dw, d/doffsets)``."""

    r, _, c = w.shape
    x = _factors(problem, w)
    eig, vec = np.linalg.eigh(problem.h0 - problem.unpack(offsets.ravel() @ x))
    smooth_eig = np.sqrt(eig * eig + (EIG_EPS_FACTOR * eps) ** 2)
    l1 = float(smooth_eig.sum())
    summed = offsets + w.sum(axis=1)
    smooth_w, smooth_sum = np.sqrt(w * w + eps * eps), np.sqrt(summed * summed + eps * eps)
    column = smooth_w.sum(axis=1) + smooth_sum
    total = l1 + 0.25 * float(np.sum(column * column))
    gap = problem.gap_constant + l1 - float(eig.sum()) + 0.5 * float(np.sum(offsets * offsets))
    radicand = gap * (2.0 * total - gap)
    if radicand > 1.0:
        value = float(np.sqrt(radicand))
        d_total, d_gap = gap / value, (total - gap) / value
    else:  # a wild line-search trial (E_gap near or below 0): the gap penalty alone steers back
        value, d_total, d_gap = 1.0, 0.0, 0.0
    if gap < egap_floor:
        value += GAP_PENALTY * (egap_floor - gap) ** 2
        d_gap -= 2.0 * GAP_PENALTY * (egap_floor - gap)

    sign = eig / smooth_eig
    g_h = problem.pack((vec * (d_total * sign + d_gap * (sign - 1.0))) @ vec.T)
    g_x = -np.outer(offsets.ravel(), g_h)
    g_lcu = d_total * 0.5 * column * summed / smooth_sum
    g_offsets = -(x @ g_h).reshape(r, c) + d_gap * offsets + g_lcu
    g_w = d_total * 0.5 * column[:, None, :] * (w / smooth_w) + g_lcu[:, None, :]

    x_target = x @ problem.target
    error, gram = _error2(problem, x, x_target)
    excess = error - err2_target
    if excess > 0.0:
        value += mu * excess * excess
        g_x += (4.0 * mu * excess / error) * (gram @ x - x_target)
    for group in range(r):
        g_w[group] += problem.atoms[group] @ g_x[group * c:(group + 1) * c].T
    return value, g_w, g_offsets


def refit(problem: Problem, w0, offsets0, stages: Sequence[Stage], *, err2_target: float,
          egap_floor: float, jitter: float = 0.0, seed: int = 0,
          log: Callable[[str], None] = lambda _: None):
    """Run the stages from ``(w0, offsets0)``; returns ``(w, offsets, history)``.

    The limits are in Ha.  ``jitter`` > 0 starts from a seeded Gaussian perturbation
    (in units of the variable scales).
    """

    w0 = np.array(w0, dtype=np.float64)
    offsets0 = np.array(offsets0, dtype=np.float64)

    def split(y):
        return (w0 + WEIGHT_SCALE * y[:w0.size].reshape(w0.shape),
                offsets0 + OFFSET_SCALE * y[w0.size:].reshape(offsets0.shape))

    y = np.zeros(w0.size + offsets0.size)
    if jitter:
        y = np.clip(jitter * np.random.default_rng(seed).standard_normal(y.size), -BOX, BOX)
    history = []
    for number, stage in enumerate(stages, 1):
        def objective(v, stage=stage):
            value, g_w, g_o = value_and_gradient(
                problem, *split(v), mu=stage.mu, eps=stage.eps,
                err2_target=err2_target - ERR2_AIM, egap_floor=egap_floor + EGAP_AIM)
            return value, np.concatenate([WEIGHT_SCALE * g_w.ravel(),
                                          OFFSET_SCALE * g_o.ravel()])

        result = minimize(objective, y, jac=True, method="L-BFGS-B", bounds=[(-BOX, BOX)] * y.size,
                          options={"maxiter": stage.iterations, "maxfun": 10 * stage.iterations,
                                   "maxcor": 30, "ftol": 0.0, "gtol": 1e-10, "maxls": 60})
        y = result.x
        row = dict(metrics(problem, *split(y)), stage=number, mu=stage.mu, eps=stage.eps,
                   iterations=int(result.nit), evaluations=int(result.nfev))
        history.append(row)
        log(f"stage {number}: mu {stage.mu:g} eps {stage.eps:g} it {row['iterations']} "
            f"evals {row['evaluations']} lambda_eff {row['lambda_eff']:.5f} "
            f"E_gap {row['E_gap']:.6f} error_2 {1e3 * row['error_2']:.4f} mHa")
    w, offsets = split(y)
    return w, offsets, history


def reencode_table(table: dict, w, offsets, one_body: Callable) -> dict:
    """The input table with new weights and new one-body rows; two-body words are copied.

    ``one_body(w_stored, native_offsets)`` returns the (N, N-1) one-body words for the
    float32-rounded weights.  Stale research-coordinate keys (``w``, ``Woff``) are dropped.
    """

    key = "words" if "words" in table else "angle_words"
    words = np.array(table[key])
    n = words.shape[1] + 1
    stored_w, stored_h2, native = words_mod.round_submitted_weights(w, offsets)
    one = np.asarray(one_body(np.asarray(stored_w, dtype=np.float64), native))
    if one.shape != (n, n - 1):
        raise ValueError(f"one-body words have shape {one.shape}, expected {(n, n - 1)}")
    words[:n] = one.astype(words.dtype)
    out = {k: v for k, v in table.items() if k not in ("w", "Woff")}
    out.update({"W": stored_w, "H2_I": stored_h2, key: words})
    if "words" in out and "angle_words" in out:
        out["angle_words"] = words
    return out
