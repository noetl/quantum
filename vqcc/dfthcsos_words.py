"""Angle-word research tools for the DFTHC-SOS verifier.

The competition decoder starts at :math:`e_0` and applies the ordered Givens
rotations in ``tree_edges``.  This module provides its exact inverse, a
deterministic error-aware word quantizer, projector-Gram weight refits, and a
thin wrapper around the *official* evaluator.

There is deliberately no competition data in this module.  Callers supply a
factorization and reference arrays, or point :func:`evaluate` at an installed
competition verifier.  The core routines depend only on NumPy and SciPy.

Determinism
-----------
All candidate sets have a fixed order and ties are broken by the integer word.
The least-squares refit uses symmetric eigendecompositions rather than a
thread-count-dependent iterative solver.  BLAS may change results in the last
few ulps, but acceptance decisions in the sweep use explicit 0.5 mHa margins.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize


FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Objective = Callable[[FloatArray, FloatArray], float]

FACTORIZATION_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")


def _unit_rows(vectors: npt.ArrayLike) -> FloatArray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("vectors must be a two-dimensional array")
    if not np.all(np.isfinite(values)):
        raise ValueError("vectors must be finite")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("vectors must have nonzero rows")
    return values / norms


def validate_tree(tree_edges: npt.ArrayLike, num_orbitals: int) -> IntArray:
    """Validate and return a parent-before-child spanning tree rooted at zero."""
    edges = np.asarray(tree_edges)
    expected = (int(num_orbitals) - 1, 2)
    if edges.shape != expected or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError(f"tree_edges must be an integer array with shape {expected}")
    edges = edges.astype(np.int64, copy=False)
    if np.any(edges < 0) or np.any(edges >= num_orbitals):
        raise ValueError("tree vertex outside [0, num_orbitals)")
    visited = {0}
    for parent, child in edges:
        if int(parent) not in visited or int(child) in visited:
            raise ValueError("tree_edges must be rooted at 0 and list parents before children")
        visited.add(int(child))
    return edges


def vectors_to_angles(V: npt.ArrayLike, tree_edges: npt.ArrayLike) -> FloatArray:
    """Return the exact inverse angles of the verifier's Givens decoder.

    Rows of ``V`` are normalized.  Rotations are undone in reverse tree order;
    ``atan2(child, parent)`` is the unique principal branch that zeros the new
    child.  Decoding the returned ``theta_over_pi`` reconstructs each input row
    to floating-point precision.  Angles may be negative; word conversion wraps
    them modulo two turns.
    """
    vectors = _unit_rows(V).copy()
    edges = validate_tree(tree_edges, vectors.shape[1])
    angles = np.zeros((vectors.shape[0], len(edges)), dtype=np.float64)
    for angle_index in range(len(edges) - 1, -1, -1):
        parent, child = edges[angle_index]
        theta = np.arctan2(vectors[:, child], vectors[:, parent])
        angles[:, angle_index] = theta / np.pi
        cosine = np.cos(theta)
        sine = np.sin(theta)
        parent_value = vectors[:, parent].copy()
        child_value = vectors[:, child].copy()
        # Apply R(theta).T, which zeros ``child`` up to roundoff.
        vectors[:, parent] = cosine * parent_value + sine * child_value
        vectors[:, child] = -sine * parent_value + cosine * child_value
    return angles


def angles_to_words(theta_over_pi: npt.ArrayLike, brot: int) -> IntArray:
    """Nearest-round angles to verifier words in ``[0, 2**brot)``.

    NumPy's ties-to-even rule is intentional and deterministic.  The decoder
    scale is ``theta/pi = word / 2**(brot - 1)`` and words wrap modulo
    ``2**brot`` (a full two-pi turn).
    """
    if not isinstance(brot, (int, np.integer)) or not 1 <= int(brot) <= 62:
        raise ValueError("brot must be an integer in [1, 62]")
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    if not np.all(np.isfinite(angles)):
        raise ValueError("angles must be finite")
    scale = 1 << (int(brot) - 1)
    modulus = 1 << int(brot)
    return np.mod(np.rint(angles * scale).astype(np.int64), modulus)


def angles_to_vectors(theta_over_pi: npt.ArrayLike, tree_edges: npt.ArrayLike) -> FloatArray:
    """Decode floating-point ``theta/pi`` values exactly like the verifier."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    if angles.ndim != 2:
        raise ValueError("angles must be a two-dimensional array")
    edges = validate_tree(tree_edges, angles.shape[1] + 1)
    vectors = np.zeros((angles.shape[0], angles.shape[1] + 1), dtype=np.float64)
    vectors[:, 0] = 1.0
    for angle_index, (parent, child) in enumerate(edges):
        theta = np.pi * angles[:, angle_index]
        cosine = np.cos(theta)
        sine = np.sin(theta)
        parent_value = vectors[:, parent].copy()
        child_value = vectors[:, child].copy()
        vectors[:, parent] = cosine * parent_value - sine * child_value
        vectors[:, child] = sine * parent_value + cosine * child_value
    return vectors


def words_to_vectors(
    angle_words: npt.ArrayLike, tree_edges: npt.ArrayLike, brot: int
) -> FloatArray:
    """Decode an integer word table with the verifier's angle convention."""
    words = np.asarray(angle_words)
    if words.ndim != 2 or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("angle_words must be a two-dimensional integer array")
    modulus = 1 << int(brot)
    if np.any(words < 0) or np.any(words >= modulus):
        raise ValueError("angle words lie outside [0, 2**brot)")
    return angles_to_vectors(words / float(1 << (int(brot) - 1)), tree_edges)


def projector_loss(target: FloatArray, decoded: FloatArray) -> float:
    """Squared Frobenius distance between two rank-one projectors."""
    overlap = float(np.dot(target, decoded))
    return 2.0 * max(0.0, 1.0 - overlap * overlap)


def _candidate_words(exact_scaled: float, current: int, modulus: int, radius: int) -> list[int]:
    floor = int(np.floor(exact_scaled))
    raw = {current % modulus}
    for offset in range(-radius, radius + 2):
        raw.add((floor + offset) % modulus)
    for offset in range(-radius, radius + 1):
        raw.add((current + offset) % modulus)
    return sorted(raw)


def _feedback_quantize_branch(
    target: FloatArray,
    exact_angles: FloatArray,
    tree_edges: IntArray,
    brot: int,
    radius: int,
) -> IntArray:
    """One reverse error-feedback sweep maximizing final vector overlap.

    The adjoint of the already-fixed suffix gives the exact final overlap for
    every floor/ceil/nearby candidate without repeatedly decoding the vector.
    Because the current word is always a candidate, the sweep cannot make the
    projector objective worse than nearest rounding.
    """
    scale = 1 << (brot - 1)
    modulus = 1 << brot
    words = angles_to_words(exact_angles[None, :], brot)[0]
    count = len(words)

    # Prefix state immediately before each rotation.  A reverse sweep changes
    # only suffix words, so these states remain valid throughout the sweep.
    prefix_parent = np.empty(count, dtype=np.float64)
    prefix_child = np.empty(count, dtype=np.float64)
    state = np.zeros(count + 1, dtype=np.float64)
    state[0] = 1.0
    for k, (parent, child) in enumerate(tree_edges):
        prefix_parent[k] = state[parent]
        prefix_child[k] = state[child]
        theta = np.pi * words[k] / scale
        cosine, sine = np.cos(theta), np.sin(theta)
        x, y = state[parent], state[child]
        state[parent] = cosine * x - sine * y
        state[child] = sine * x + cosine * y

    overlap = float(np.dot(target, state))
    adjoint = np.array(target, copy=True)
    tolerance = 8.0 * np.finfo(np.float64).eps
    for k in range(count - 1, -1, -1):
        parent, child = tree_edges[k]
        x, y = prefix_parent[k], prefix_child[k]
        current_theta = np.pi * words[k] / scale
        current_c, current_s = np.cos(current_theta), np.sin(current_theta)
        current_local = (
            adjoint[parent] * (current_c * x - current_s * y)
            + adjoint[child] * (current_s * x + current_c * y)
        )
        constant = overlap - current_local

        best_word = int(words[k])
        best_overlap = overlap
        best_value = overlap * overlap
        candidates = _candidate_words(exact_angles[k] * scale, best_word, modulus, radius)
        for word in candidates:
            theta = np.pi * word / scale
            cosine, sine = np.cos(theta), np.sin(theta)
            value = constant + (
                adjoint[parent] * (cosine * x - sine * y)
                + adjoint[child] * (sine * x + cosine * y)
            )
            objective = value * value
            if objective > best_value + tolerance or (
                abs(objective - best_value) <= tolerance and word < best_word
            ):
                best_word, best_overlap, best_value = word, float(value), float(objective)
        words[k] = best_word
        overlap = best_overlap

        theta = np.pi * best_word / scale
        cosine, sine = np.cos(theta), np.sin(theta)
        z_parent, z_child = adjoint[parent], adjoint[child]
        adjoint[parent] = cosine * z_parent + sine * z_child
        adjoint[child] = -sine * z_parent + cosine * z_child
    return words


def _generic_coordinate_descent(
    target: FloatArray,
    exact_angles: FloatArray,
    tree_edges: IntArray,
    brot: int,
    objective: Objective,
    radius: int,
    passes: int,
) -> IntArray:
    """Small-problem fallback for caller-supplied vector objectives."""
    scale = 1 << (brot - 1)
    modulus = 1 << brot
    words = angles_to_words(exact_angles[None, :], brot)[0]
    decoded = words_to_vectors(words[None, :], tree_edges, brot)[0]
    best = float(objective(target, decoded))
    for _ in range(max(1, passes)):
        changed = False
        for k in range(len(words) - 1, -1, -1):
            best_word = int(words[k])
            for word in _candidate_words(exact_angles[k] * scale, best_word, modulus, radius):
                trial = words.copy()
                trial[k] = word
                vector = words_to_vectors(trial[None, :], tree_edges, brot)[0]
                value = float(objective(target, vector))
                if value < best - 1e-15 or (abs(value - best) <= 1e-15 and word < best_word):
                    best, best_word = value, word
            if best_word != words[k]:
                words[k] = best_word
                changed = True
        if not changed:
            break
    return words


def quantize_vectors(
    V: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    *,
    radius: int = 1,
    objective: Objective | None = None,
    passes: int = 1,
    try_global_sign: bool = True,
) -> IntArray:
    """Error-aware floor/ceil/nearby quantization of unit-vector rows.

    The default objective is the exact rank-one-projector error, appropriate
    for both DFTHC vector families.  A reverse sequential error-feedback sweep
    evaluates how each word affects the *final* decoded vector, and is
    guaranteed not to worsen nearest rounding.  ``try_global_sign`` also tests
    the equivalent ``-v`` projector branch.

    A custom ``objective(target, decoded)`` uses deterministic coordinate
    descent.  It is intended for small synthetic objectives; coupled DFTHC
    projector objectives are handled by :func:`refine_projector_group`.
    """
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    vectors = _unit_rows(V)
    edges = validate_tree(tree_edges, vectors.shape[1])
    result = np.empty((len(vectors), vectors.shape[1] - 1), dtype=np.int64)
    # A global sign is equivalent only for projector-like objectives.  An
    # arbitrary caller objective may distinguish v from -v.
    branches = (1.0, -1.0) if try_global_sign and objective is None else (1.0,)
    chosen_objective = projector_loss if objective is None else objective

    for row, target in enumerate(vectors):
        best_words: IntArray | None = None
        best_value = float("inf")
        for sign in branches:
            signed = sign * target
            angles = vectors_to_angles(signed[None, :], edges)[0]
            if objective is None:
                words = _feedback_quantize_branch(signed, angles, edges, int(brot), radius)
            else:
                words = _generic_coordinate_descent(
                    signed, angles, edges, int(brot), objective, radius, passes
                )
            decoded = words_to_vectors(words[None, :], edges, int(brot))[0]
            value = float(chosen_objective(signed, decoded))
            key = tuple(int(x) for x in words)
            old_key = () if best_words is None else tuple(int(x) for x in best_words)
            if value < best_value - 1e-15 or (
                abs(value - best_value) <= 1e-15 and (best_words is None or key < old_key)
            ):
                best_value, best_words = value, words
        assert best_words is not None
        result[row] = best_words
    return result


def refine_projector_group(
    angle_words: npt.ArrayLike,
    ideal_vectors: npt.ArrayLike,
    coefficients: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    *,
    radius: int = 1,
    passes: int = 1,
) -> IntArray:
    """Coordinate-descent words for a coupled weighted-projector objective.

    This minimizes

    ``sum_c ||sum_b coeff[b,c] (q_b q_b.T - u_b u_b.T)||_F**2``

    using only vector Gram matrices.  It is used for the 76 weighted one-body
    eigenprojectors and is also available for individual ``(rho, b)`` groups.
    The starting word is always a candidate, so the objective is monotone.
    """
    words = np.asarray(angle_words, dtype=np.int64).copy()
    ideal = _unit_rows(ideal_vectors)
    coeff = np.asarray(coefficients, dtype=np.float64)
    if coeff.ndim == 1:
        coeff = coeff[:, None]
    if words.shape != (len(ideal), ideal.shape[1] - 1) or coeff.shape[0] != len(ideal):
        raise ValueError("incompatible words, vectors, and coefficients")
    edges = validate_tree(tree_edges, ideal.shape[1])
    gram_weights = coeff @ coeff.T
    scale, modulus = 1 << (brot - 1), 1 << brot
    exact_angles = vectors_to_angles(ideal, edges)
    decoded = words_to_vectors(words, edges, brot)

    for _ in range(max(1, passes)):
        changed = False
        for b in range(len(ideal)):
            others = np.arange(len(ideal)) != b
            # Prefix states are unchanged during this reverse sweep.  The
            # suffix matrix turns a local two-coordinate change into the
            # final decoded-vector change in O(N), avoiding O(N) decodes for
            # every candidate word.
            prefix_parent = np.empty(words.shape[1], dtype=np.float64)
            prefix_child = np.empty(words.shape[1], dtype=np.float64)
            state = np.zeros(ideal.shape[1], dtype=np.float64)
            state[0] = 1.0
            for k, (parent, child) in enumerate(edges):
                prefix_parent[k], prefix_child[k] = state[parent], state[child]
                theta = np.pi * words[b, k] / scale
                cosine, sine = np.cos(theta), np.sin(theta)
                x, y = state[parent], state[child]
                state[parent] = cosine * x - sine * y
                state[child] = sine * x + cosine * y
            suffix = np.eye(ideal.shape[1], dtype=np.float64)
            for k in range(words.shape[1] - 1, -1, -1):
                parent, child = edges[k]
                old_word = int(words[b, k])
                best_word = old_word
                best_vector = decoded[b]
                best_value = float("inf")
                candidates = _candidate_words(
                    exact_angles[b, k] * scale, old_word, modulus, radius
                )
                current_theta = np.pi * old_word / scale
                current_cosine, current_sine = np.cos(current_theta), np.sin(current_theta)
                x, y = prefix_parent[k], prefix_child[k]
                old_parent = current_cosine * x - current_sine * y
                old_child = current_sine * x + current_cosine * y
                trial_theta = np.pi * np.asarray(candidates, dtype=np.float64) / scale
                trial_cosine, trial_sine = np.cos(trial_theta), np.sin(trial_theta)
                new_parent = trial_cosine * x - trial_sine * y
                new_child = trial_sine * x + trial_cosine * y
                vectors = (
                    decoded[b][None, :]
                    + (new_parent - old_parent)[:, None] * suffix[:, parent][None, :]
                    + (new_child - old_child)[:, None] * suffix[:, child][None, :]
                )
                for word, vector in zip(candidates, vectors, strict=True):
                    pred = vector @ decoded[others].T
                    target = vector @ ideal.T
                    value = (
                        2.0 * np.dot(gram_weights[b, others], pred * pred)
                        + gram_weights[b, b]
                        - 2.0 * np.dot(gram_weights[b], target * target)
                    )
                    if value < best_value - 1e-14 or (
                        abs(value - best_value) <= 1e-14 and word < best_word
                    ):
                        best_value, best_word, best_vector = float(value), word, vector
                if best_word != old_word:
                    words[b, k] = best_word
                    decoded[b] = best_vector
                    changed = True
                # For the next earlier coordinate, the suffix also contains
                # the now-final rotation k: S_new = S_old @ R_k.
                theta = np.pi * best_word / scale
                cosine, sine = np.cos(theta), np.sin(theta)
                old_parent_column = suffix[:, parent].copy()
                old_child_column = suffix[:, child].copy()
                suffix[:, parent] = cosine * old_parent_column + sine * old_child_column
                suffix[:, child] = -sine * old_parent_column + cosine * old_child_column
        if not changed:
            break
    return words


def projector_reconstruction_loss(
    quantized_vectors: npt.ArrayLike,
    ideal_vectors: npt.ArrayLike,
    coefficients: npt.ArrayLike,
) -> float:
    """Gram-only value of the coupled objective in ``refine_projector_group``."""
    q = _unit_rows(quantized_vectors)
    u = _unit_rows(ideal_vectors)
    coeff = np.asarray(coefficients, dtype=np.float64)
    if coeff.ndim == 1:
        coeff = coeff[:, None]
    weights = coeff @ coeff.T
    qq, uu, qu = q @ q.T, u @ u.T, q @ u.T
    return float(np.sum(weights * (qq * qq + uu * uu - 2.0 * qu * qu)))


def reconstruct_x(two_body_vectors: npt.ArrayLike, weights: npt.ArrayLike) -> FloatArray:
    """Build symmetric ``X[r,c] = sum_b w[r,b,c] u[r,b] u[r,b].T``."""
    u = np.asarray(two_body_vectors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if u.ndim != 3 or w.ndim != 3 or u.shape[:2] != w.shape[:2]:
        raise ValueError("two_body_vectors and weights must have shapes (R,B,N), (R,B,C)")
    u = u / np.linalg.norm(u, axis=2, keepdims=True)
    return np.einsum("rbp,rbq,rbc->rcpq", u, u, w, optimize=True)


def refit_weights(
    ideal_vectors: npt.ArrayLike,
    quantized_vectors: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    rcond: float = 1e-9,
    ridge: float = 0.0,
) -> FloatArray:
    """Refit lowercase ``w`` after vector quantization using projector Grams.

    For every ``rho`` and all ``C`` columns at once, solve

    ``min_w || P_quant w - P_exact w_baseline ||_F``

    where column ``b`` of ``P`` is ``vec(u_b u_b.T)``.  Its normal matrix is
    simply ``(u_b dot u_d)**2``.  Eigenvalue truncation and optional scaled
    ridge regularization keep nearly dependent projector bases stable.
    """
    ideal = np.asarray(ideal_vectors, dtype=np.float64)
    quantized = np.asarray(quantized_vectors, dtype=np.float64)
    original = np.asarray(weights, dtype=np.float64)
    if ideal.shape != quantized.shape or ideal.shape[:2] != original.shape[:2]:
        raise ValueError("incompatible vector and weight shapes")
    ideal = ideal / np.linalg.norm(ideal, axis=2, keepdims=True)
    quantized = quantized / np.linalg.norm(quantized, axis=2, keepdims=True)
    fitted = np.empty_like(original)
    for rho in range(original.shape[0]):
        normal = np.square(quantized[rho] @ quantized[rho].T)
        cross = np.square(quantized[rho] @ ideal[rho].T)
        rhs = cross @ original[rho]
        eigenvalues, eigenvectors = np.linalg.eigh(normal)
        scale = max(float(eigenvalues[-1]), 1.0)
        cutoff = max(float(ridge) * scale, float(rcond) * scale)
        inverse = np.where(eigenvalues > cutoff, 1.0 / (eigenvalues + ridge * scale), 0.0)
        fitted[rho] = (eigenvectors * inverse) @ (eigenvectors.T @ rhs)
    return fitted


@dataclass(frozen=True)
class GlobalWeightFit:
    """Result of :func:`refit_weights_global`."""

    weights: FloatArray
    error_2: float
    iterations: int
    evaluations: int


def _two_body_error_details(
    two_body_vectors: npt.ArrayLike,
    weights: npt.ArrayLike,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    gradient: bool = True,
) -> tuple[float, FloatArray | None, FloatArray | None]:
    vectors = np.asarray(two_body_vectors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    factors = reconstruct_x(vectors, w)
    flat_factors = factors.reshape(-1, factors.shape[-2], factors.shape[-1])
    residual = np.einsum("ipq,irs->pqrs", flat_factors, flat_factors, optimize=True)
    residual -= np.asarray(tei, dtype=np.float64)
    shift = np.asarray(S, dtype=np.float64)
    diagonal = np.arange(factors.shape[-1])
    residual[:, :, diagonal, diagonal] -= 0.5 * shift[:, :, None]
    residual[diagonal, diagonal, :, :] -= 0.5 * shift[None, :, :]
    squared_error = float(np.dot(residual.ravel(), residual.ravel()))
    if not gradient:
        return float(np.sqrt(squared_error)), None, None
    factor_gradient = 4.0 * np.einsum(
        "pqrs,irs->ipq", residual, flat_factors, optimize=True
    )
    factor_gradient = factor_gradient.reshape(factors.shape)
    unit = vectors / np.linalg.norm(vectors, axis=2, keepdims=True)
    weight_gradient = np.einsum(
        "rbp,rcpq,rbq->rbc", unit, factor_gradient, unit, optimize=True
    )
    return float(np.sqrt(squared_error)), weight_gradient, factor_gradient


def two_body_error_and_gradient(
    two_body_vectors: npt.ArrayLike,
    weights: npt.ArrayLike,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    gradient: bool = True,
) -> tuple[float, FloatArray | None]:
    """Exact verifier ``error_2`` and its analytic lowercase-weight gradient.

    This intentionally materializes the ``N**4`` residual, as the official
    evaluator does.  It is a research/fit kernel for MS-A2, not a unit-test
    path.  For ``F = error_2**2``, ``dF/dX_i = 4 R X_i`` and contraction with
    ``u_b u_b.T`` gives ``dF/dw[r,b,c]``.
    """
    error, weight_gradient, _ = _two_body_error_details(
        two_body_vectors, weights, S, tei, gradient=gradient
    )
    return error, weight_gradient


def refit_weights_global(
    two_body_vectors: npt.ArrayLike,
    initial_weights: npt.ArrayLike,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    maxiter: int = 8,
    anchor: npt.ArrayLike | None = None,
    ridge: float = 0.0,
) -> GlobalWeightFit:
    """Gauss/Newton-style L-BFGS refit against the true global ``error_2``.

    The projector-Gram fit is an excellent initializer but targets the
    baseline factors rather than the reference ERI tensor.  This short,
    fixed-iteration analytic-gradient pass lowers that factorization floor.
    ``ridge`` optionally anchors the fit to ``anchor`` (or the initial point).
    """
    vectors = np.asarray(two_body_vectors, dtype=np.float64)
    initial = np.asarray(initial_weights, dtype=np.float64)
    reference = initial if anchor is None else np.asarray(anchor, dtype=np.float64)
    if reference.shape != initial.shape:
        raise ValueError("anchor and initial_weights must have the same shape")
    # Scaling avoids premature convergence when error_2**2 is about 1e-4.
    objective_scale = 1.0e6

    def value_and_gradient(flat: FloatArray) -> tuple[float, FloatArray]:
        current = flat.reshape(initial.shape)
        error, grad_squared = two_body_error_and_gradient(
            vectors, current, S, tei, gradient=True
        )
        assert grad_squared is not None
        delta = current - reference
        value = error * error + float(ridge) * float(np.dot(delta.ravel(), delta.ravel()))
        grad = grad_squared + 2.0 * float(ridge) * delta
        return objective_scale * value, objective_scale * grad.ravel()

    result = minimize(
        value_and_gradient,
        initial.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": int(maxiter),
            "maxcor": 6,
            "ftol": 1e-14,
            "gtol": 1e-10,
            "maxls": 20,
        },
    )
    fitted = np.asarray(result.x, dtype=np.float64).reshape(initial.shape)
    final_error, _ = two_body_error_and_gradient(vectors, fitted, S, tei, gradient=False)
    return GlobalWeightFit(
        weights=fitted,
        error_2=float(final_error),
        iterations=int(getattr(result, "nit", 0)),
        evaluations=int(getattr(result, "nfev", 0)),
    )


@dataclass(frozen=True)
class GlobalWordFit:
    """Result of :func:`refine_words_global_error`."""

    words: IntArray
    error_2: float
    rounds: int
    changes: int


def refine_words_global_error(
    angle_words: npt.ArrayLike,
    ideal_vectors: npt.ArrayLike,
    weights: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    radius: int = 1,
    max_rounds: int = 3,
    max_changes: int = 384,
) -> GlobalWordFit:
    """Discrete word refinement driven by the true global ``error_2**2`` gradient.

    Each round computes the exact ``N**4`` residual gradient, finds the best
    one-word move for every two-body vector using suffix propagation, then
    applies the most promising moves.  A deterministic halving line search
    accepts a batch only when the exact global error decreases.
    """
    words = np.asarray(angle_words, dtype=np.int64).copy()
    ideal = np.asarray(ideal_vectors, dtype=np.float64)
    if ideal.ndim != 3 or words.shape != (*ideal.shape[:2], ideal.shape[2] - 1):
        raise ValueError("words and ideal_vectors must have shapes (R,B,N-1), (R,B,N)")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape[:2] != ideal.shape[:2]:
        raise ValueError("weights must have shape (R,B,C)")
    edges = validate_tree(tree_edges, ideal.shape[-1])
    scale, modulus = 1 << (int(brot) - 1), 1 << int(brot)
    exact_angles = vectors_to_angles(ideal.reshape(-1, ideal.shape[-1]), edges).reshape(
        *words.shape
    )
    total_changes = 0
    completed_rounds = 0

    for _ in range(max(0, int(max_rounds))):
        decoded = words_to_vectors(words.reshape(-1, words.shape[-1]), edges, brot).reshape(
            ideal.shape
        )
        error, _, factor_gradient = _two_body_error_details(
            decoded, w, S, tei, gradient=True
        )
        assert factor_gradient is not None
        symmetric_gradient = factor_gradient + np.swapaxes(factor_gradient, -1, -2)
        vector_gradient = np.einsum(
            "rbc,rcpq,rbq->rbp", w, symmetric_gradient, decoded, optimize=True
        )
        proposals: list[tuple[float, int, int, int, int]] = []

        for rho in range(words.shape[0]):
            for basis in range(words.shape[1]):
                row_words = words[rho, basis]
                current_vector = decoded[rho, basis]
                grad = vector_gradient[rho, basis]
                prefix_parent = np.empty(words.shape[2], dtype=np.float64)
                prefix_child = np.empty(words.shape[2], dtype=np.float64)
                state = np.zeros(ideal.shape[-1], dtype=np.float64)
                state[0] = 1.0
                for k, (parent, child) in enumerate(edges):
                    prefix_parent[k], prefix_child[k] = state[parent], state[child]
                    theta = np.pi * row_words[k] / scale
                    cosine, sine = np.cos(theta), np.sin(theta)
                    x, y = state[parent], state[child]
                    state[parent] = cosine * x - sine * y
                    state[child] = sine * x + cosine * y
                suffix = np.eye(ideal.shape[-1], dtype=np.float64)
                best: tuple[float, int, int] | None = None
                for k in range(words.shape[2] - 1, -1, -1):
                    parent, child = edges[k]
                    old_word = int(row_words[k])
                    theta = np.pi * old_word / scale
                    cosine, sine = np.cos(theta), np.sin(theta)
                    x, y = prefix_parent[k], prefix_child[k]
                    old_parent = cosine * x - sine * y
                    old_child = sine * x + cosine * y
                    candidates = _candidate_words(
                        exact_angles[rho, basis, k] * scale,
                        old_word,
                        modulus,
                        radius,
                    )
                    trial_theta = np.pi * np.asarray(candidates, dtype=np.float64) / scale
                    trial_cosine, trial_sine = np.cos(trial_theta), np.sin(trial_theta)
                    new_parent = trial_cosine * x - trial_sine * y
                    new_child = trial_sine * x + trial_cosine * y
                    differences = (
                        (new_parent - old_parent)[:, None] * suffix[:, parent][None, :]
                        + (new_child - old_child)[:, None] * suffix[:, child][None, :]
                    )
                    predicted = differences @ grad
                    for word, value in zip(candidates, predicted, strict=True):
                        proposal = (float(value), k, int(word))
                        if word != old_word and (
                            best is None
                            or proposal[0] < best[0] - 1e-18
                            or (abs(proposal[0] - best[0]) <= 1e-18 and proposal[1:] < best[1:])
                        ):
                            best = proposal
                    old_parent_column = suffix[:, parent].copy()
                    old_child_column = suffix[:, child].copy()
                    suffix[:, parent] = cosine * old_parent_column + sine * old_child_column
                    suffix[:, child] = -sine * old_parent_column + cosine * old_child_column
                if best is not None and best[0] < -1e-18:
                    proposals.append((best[0], rho, basis, best[1], best[2]))

        proposals.sort()
        take = min(int(max_changes), len(proposals))
        accepted_words: IntArray | None = None
        accepted_error = error
        while take > 0:
            trial_words = words.copy()
            for _, rho, basis, k, word in proposals[:take]:
                trial_words[rho, basis, k] = word
            trial_vectors = words_to_vectors(
                trial_words.reshape(-1, trial_words.shape[-1]), edges, brot
            ).reshape(ideal.shape)
            trial_error, _, _ = _two_body_error_details(
                trial_vectors, w, S, tei, gradient=False
            )
            if trial_error < accepted_error - 1e-15:
                accepted_words, accepted_error = trial_words, trial_error
                break
            take //= 2
        if accepted_words is None:
            break
        words = accepted_words
        total_changes += take
        completed_rounds += 1

    final_vectors = words_to_vectors(
        words.reshape(-1, words.shape[-1]), edges, brot
    ).reshape(ideal.shape)
    final_error, _, _ = _two_body_error_details(final_vectors, w, S, tei, gradient=False)
    return GlobalWordFit(
        words=words,
        error_2=float(final_error),
        rounds=completed_rounds,
        changes=total_changes,
    )


@dataclass(frozen=True)
class OffsetFit:
    """Result of :func:`refit_identity_offsets`."""

    offsets: FloatArray
    Lambda: float
    E_gap: float
    lambda_eff: float
    iterations: int


def _offset_metrics_and_gradient(
    flat_offsets: FloatArray,
    *,
    h1_base: FloatArray,
    X: FloatArray,
    weights: FloatArray,
    gap_constant: float,
) -> tuple[tuple[float, float, float], tuple[FloatArray, FloatArray]]:
    offsets = flat_offsets.reshape(X.shape[:2])
    h1_prime = h1_base - np.einsum("rc,rcpq->pq", offsets, X, optimize=True)
    eigenvalues, eigenvectors = np.linalg.eigh(h1_prime)
    signs = np.sign(eigenvalues)
    sign_matrix = (eigenvectors * signs) @ eigenvectors.T
    d_lambda_h1 = -np.einsum("pq,rcpq->rc", sign_matrix, X, optimize=True)
    traces = np.trace(X, axis1=2, axis2=3)
    lambda_h1 = float(np.sum(np.abs(eigenvalues)))

    weight_l1 = np.sum(np.abs(weights), axis=1)
    w_B = offsets + np.sum(weights, axis=1)
    lcu_terms = weight_l1 + np.abs(w_B)
    lambda_h2 = 0.25 * float(np.sum(lcu_terms * lcu_terms))
    d_lambda_h2 = 0.5 * lcu_terms * np.sign(w_B)
    Lambda = lambda_h1 + lambda_h2

    E_gap = gap_constant + lambda_h1 - float(np.sum(eigenvalues)) + 0.5 * float(
        np.sum(offsets * offsets)
    )
    d_gap = d_lambda_h1 + traces + offsets
    d_lambda = d_lambda_h1 + d_lambda_h2
    radicand = E_gap * (2.0 * Lambda - E_gap)
    lambda_eff = float(np.sqrt(radicand)) if radicand > 0.0 else float("inf")
    return (Lambda, E_gap, lambda_eff), (d_lambda.ravel(), d_gap.ravel())


def refit_identity_offsets(
    X: npt.ArrayLike,
    weights: npt.ArrayLike,
    initial_offsets: npt.ArrayLike,
    h1_thc: npt.ArrayLike,
    S: npt.ArrayLike,
    beta_1: float,
    electrons: int,
    ecore: float,
    energy_upper: float,
    *,
    target_gap: float = 3.9200,
    maxiter: int = 30,
    penalty: float = 2.0e5,
    polish_steps: int = 48,
) -> OffsetFit:
    """Lower ``lambda_eff`` by L-BFGS refitting the native identity offsets.

    The exact analytic gradients include the eigenspectrum of ``h1_prime``,
    the two-body LCU one-norm, and ``E_gap``.  A quadratic barrier keeps the
    requested gap margin.  If the optimizer crosses it, a deterministic
    segment bisection returns to the feasible side.
    """
    factors = np.asarray(X, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    initial = np.asarray(initial_offsets, dtype=np.float64)
    if factors.shape[:2] != initial.shape or w.shape[::2] != initial.shape:
        # w.shape[::2] is (R,C) for (R,B,C).
        raise ValueError("incompatible X, weights, and identity-offset shapes")
    h1_base = (
        np.asarray(h1_thc, dtype=np.float64)
        - 0.5 * int(electrons) * np.asarray(S, dtype=np.float64)
        + float(beta_1) * np.eye(factors.shape[-1])
    )
    gap_constant = float(energy_upper) - float(ecore) + int(electrons) * float(beta_1)

    def value_and_gradient(flat: FloatArray) -> tuple[float, FloatArray]:
        metrics, gradients = _offset_metrics_and_gradient(
            flat, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
        )
        Lambda, gap, effective = metrics
        d_lambda, d_gap = gradients
        if not np.isfinite(effective):
            return 1e30, np.zeros_like(flat)
        d_effective = (gap * d_lambda + (Lambda - gap) * d_gap) / effective
        shortfall = max(0.0, target_gap - gap)
        value = effective + penalty * shortfall * shortfall
        if shortfall:
            d_effective = d_effective - 2.0 * penalty * shortfall * d_gap
        return float(value), np.asarray(d_effective, dtype=np.float64)

    result = minimize(
        value_and_gradient,
        initial.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-8, "maxls": 30},
    )
    candidate = np.asarray(result.x, dtype=np.float64)
    start_metrics, _ = _offset_metrics_and_gradient(
        initial.ravel(), h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
    )
    candidate_metrics, _ = _offset_metrics_and_gradient(
        candidate, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
    )

    if candidate_metrics[1] < target_gap <= start_metrics[1]:
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            trial = initial.ravel() + middle * (candidate - initial.ravel())
            metrics, _ = _offset_metrics_and_gradient(
                trial, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
            )
            if metrics[1] >= target_gap:
                low = middle
            else:
                high = middle
        candidate = initial.ravel() + low * (candidate - initial.ravel())
        candidate_metrics, _ = _offset_metrics_and_gradient(
            candidate, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
        )

    # A failed L-BFGS line search must never make the result worse.
    if candidate_metrics[1] < target_gap or candidate_metrics[2] > start_metrics[2]:
        candidate = initial.ravel()
        candidate_metrics = start_metrics

    # The nuclear norm of h1_prime is nonsmooth when an eigenvalue crosses
    # zero.  A short normalized-gradient/backtracking polish is more robust at
    # those kinks than relying on the quasi-Newton line search alone.
    current = candidate.copy()
    current_metrics = candidate_metrics
    step = 0.004
    completed = 0
    for _ in range(max(0, int(polish_steps))):
        metrics, gradients = _offset_metrics_and_gradient(
            current, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
        )
        d_lambda, d_gap = gradients
        effective_gradient = (
            metrics[1] * d_lambda + (metrics[0] - metrics[1]) * d_gap
        ) / metrics[2]
        norm = float(np.linalg.norm(effective_gradient))
        if not np.isfinite(norm) or norm == 0.0:
            break
        direction = -effective_gradient / norm
        accepted = False
        trial_step = step
        for _ in range(20):
            trial = current + trial_step * direction
            trial_metrics, _ = _offset_metrics_and_gradient(
                trial, h1_base=h1_base, X=factors, weights=w, gap_constant=gap_constant
            )
            if (
                trial_metrics[1] >= target_gap
                and trial_metrics[2] < current_metrics[2] - 1e-12
            ):
                current, current_metrics = trial, trial_metrics
                step = min(0.02, 1.4 * trial_step)
                accepted = True
                completed += 1
                break
            trial_step *= 0.5
        if not accepted:
            step *= 0.25
        if step < 1e-12:
            break
    candidate, candidate_metrics = current, current_metrics
    return OffsetFit(
        offsets=candidate.reshape(initial.shape),
        Lambda=float(candidate_metrics[0]),
        E_gap=float(candidate_metrics[1]),
        lambda_eff=float(candidate_metrics[2]),
        iterations=int(getattr(result, "nit", 0)) + completed,
    )


def h1_prime_eigensystem(
    h1_thc: npt.ArrayLike,
    S: npt.ArrayLike,
    beta_1: float,
    electrons: int,
    identity_offsets: npt.ArrayLike,
    X: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    """Return eigenvalues and row eigenvectors of verifier ``h1_prime``."""
    h1 = (
        np.asarray(h1_thc, dtype=np.float64)
        - 0.5 * int(electrons) * np.asarray(S, dtype=np.float64)
        + float(beta_1) * np.eye(np.shape(h1_thc)[0])
        - np.einsum("rc,rcpq->pq", identity_offsets, X, optimize=True)
    )
    eigenvalues, columns = np.linalg.eigh(h1)
    return eigenvalues, columns.T


def path_tree(num_orbitals: int, order: Sequence[int] | None = None) -> IntArray:
    """A parent-before-child path rooted at orbital zero."""
    if order is None:
        order = tuple(range(num_orbitals))
    order = tuple(int(x) for x in order)
    if len(order) != num_orbitals or order[0] != 0 or set(order) != set(range(num_orbitals)):
        raise ValueError("order must be a permutation beginning with zero")
    return np.asarray(list(zip(order[:-1], order[1:], strict=True)), dtype=np.int64)


def star_tree(num_orbitals: int, order: Sequence[int] | None = None) -> IntArray:
    """A depth-one tree rooted at orbital zero."""
    tail = list(range(1, num_orbitals)) if order is None else [int(x) for x in order[1:]]
    if sorted(tail) != list(range(1, num_orbitals)):
        raise ValueError("order must be a permutation beginning with zero")
    return np.asarray([(0, child) for child in tail], dtype=np.int64)


def _bit_reverse(value: int, bits: int) -> int:
    result = 0
    for _ in range(bits):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


def log_depth_tree(num_orbitals: int, order: Sequence[int] | None = None) -> IntArray:
    """The starter-kit log-depth tree, optionally relabelled by ``order``."""
    logical_edges: list[tuple[int, int]] = []
    width = 1
    while width < num_orbitals:
        bits = width.bit_length() - 1
        for raw in range(width):
            parent = _bit_reverse(raw, bits)
            child = parent + width
            if child < num_orbitals:
                logical_edges.append((parent, child))
        width *= 2
    if order is None:
        order = tuple(range(num_orbitals))
    order = tuple(int(x) for x in order)
    if len(order) != num_orbitals or order[0] != 0 or set(order) != set(range(num_orbitals)):
        raise ValueError("order must be a permutation beginning with zero")
    return np.asarray([(order[p], order[c]) for p, c in logical_edges], dtype=np.int64)


def magnitude_order(vectors: npt.ArrayLike) -> tuple[int, ...]:
    """Order orbitals (root fixed) by decreasing RMS magnitude over rows."""
    values = _unit_rows(vectors)
    importance = np.sqrt(np.mean(values * values, axis=0))
    tail = sorted(range(1, values.shape[1]), key=lambda i: (-importance[i], i))
    return (0, *tail)


def load_factorization_arrays(
    factorization: str | Path | Mapping[str, npt.ArrayLike],
) -> dict[str, np.ndarray]:
    """Copy the five submitted factorization arrays without pickle support."""
    if isinstance(factorization, Mapping):
        return {key: np.array(factorization[key]) for key in FACTORIZATION_KEYS}
    with np.load(Path(factorization), allow_pickle=False) as archive:
        return {key: np.array(archive[key]) for key in FACTORIZATION_KEYS}


def round_submitted_weights(
    weights: npt.ArrayLike,
    identity_offsets: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], FloatArray]:
    """Round submitted ``W``/``H2_I`` and recover the native offsets used.

    The archive stores both arrays as float32.  The verifier reconstructs the
    native identity offset as ``float64(H2_I) - sum_b(float64(W))``; doing that
    subtraction here keeps one-body construction and official evaluation in
    exact agreement with the bytes that will be submitted.
    """
    stored_weights = np.asarray(weights, dtype=np.float32)
    weight_sum = np.sum(np.asarray(stored_weights, dtype=np.float64), axis=1)
    stored_h2_i = np.asarray(np.asarray(identity_offsets, dtype=np.float64) + weight_sum, dtype=np.float32)
    native_offsets = np.asarray(stored_h2_i, dtype=np.float64) - weight_sum
    return stored_weights, stored_h2_i, native_offsets


def _verifier_parent(verifier_root: str | Path | None) -> Path:
    if verifier_root is not None:
        root = Path(verifier_root)
    else:
        data = os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA")
        if not data:
            raise RuntimeError("set VQCC_DATA_DIR/DATA or pass verifier_root")
        root = Path(data) / "verifiers"
    if (root / "dfthcsos" / "verify.py").is_file():
        return root
    if (root / "verify.py").is_file() and root.name == "dfthcsos":
        return root.parent
    raise FileNotFoundError(f"cannot find dfthcsos/verify.py under {root}")


def evaluate(
    factorization: str | Path | Mapping[str, npt.ArrayLike],
    angle_words: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    *,
    weights: npt.ArrayLike | None = None,
    identity_offsets: npt.ArrayLike | None = None,
    verifier_root: str | Path | None = None,
) -> dict[str, float | bool]:
    """Evaluate words with the official ``load_inputs`` and ``evaluate_words``.

    A temporary NPZ is always written, including for in-memory inputs.  If
    supplied, ``weights`` replaces submitted lowercase ``W`` and
    ``identity_offsets`` is the verifier-native ``W_rho_c``; the submitted
    ``H2_I`` is therefore ``identity_offsets + sum_b(weights)``.
    """
    params = load_factorization_arrays(factorization)
    if weights is not None:
        params["W"] = np.asarray(weights, dtype=np.float32)
    native_w = None if identity_offsets is None else np.asarray(identity_offsets, dtype=np.float64)
    if native_w is not None:
        weight_sum = np.sum(np.asarray(params["W"], dtype=np.float64), axis=1)
        params["H2_I"] = np.asarray(native_w + weight_sum, dtype=np.float32)
    params["tree_edges"] = np.asarray(tree_edges, dtype=np.int64)

    parent = _verifier_parent(verifier_root)
    parent_string = str(parent)
    if parent_string not in sys.path:
        sys.path.insert(0, parent_string)
    verifier = importlib.import_module("dfthcsos.verify")
    with tempfile.TemporaryDirectory(prefix="dfthcsos-words-") as directory:
        path = Path(directory) / "submission.npz"
        np.savez(path, **params)
        inputs = verifier.load_inputs(path)
        metrics = verifier.evaluate_words(inputs, angle_words, tree_edges, int(brot))
    return {key: (bool(value) if isinstance(value, (bool, np.bool_)) else float(value)) for key, value in metrics.items()}


def save_candidate(
    path: str | Path,
    factorization: str | Path | Mapping[str, npt.ArrayLike],
    angle_words: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    *,
    weights: npt.ArrayLike | None = None,
    identity_offsets: npt.ArrayLike | None = None,
) -> Path:
    """Save a verifier-ready research NPZ plus its angle words and bit width."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    params = load_factorization_arrays(factorization)
    if weights is not None:
        params["W"] = np.asarray(weights, dtype=np.float32)
    if identity_offsets is not None:
        weight_sum = np.sum(np.asarray(params["W"], dtype=np.float64), axis=1)
        params["H2_I"] = np.asarray(
            np.asarray(identity_offsets, dtype=np.float64) + weight_sum,
            dtype=np.float32,
        )
    params.update(
        tree_edges=np.asarray(tree_edges, dtype=np.int64),
        angle_words=np.asarray(angle_words, dtype=np.int64),
        brot=np.asarray(int(brot), dtype=np.int64),
    )
    np.savez(destination, **params)
    return destination


_BUILD_CACHE: dict[str, tuple[Path, dict[str, np.ndarray], Any, FloatArray, IntArray]] = {}
_EXACT_WEIGHT_CACHE: dict[tuple[str, int], FloatArray] = {}


def _build_inputs(data_dir: str | Path) -> tuple[Path, dict[str, np.ndarray], Any, FloatArray, IntArray]:
    data = Path(data_dir).expanduser().resolve()
    baseline = data / "sample_submission" / "dfthcsos" / "submission.npz"
    if not baseline.is_file():
        raise FileNotFoundError(f"baseline factorization not found: {baseline}")
    key = str(baseline)
    if key in _BUILD_CACHE:
        return _BUILD_CACHE[key]
    parent = _verifier_parent(data / "verifiers")
    parent_string = str(parent)
    if parent_string not in sys.path:
        sys.path.insert(0, parent_string)
    verifier = importlib.import_module("dfthcsos.verify")
    params = load_factorization_arrays(baseline)
    inputs = verifier.load_inputs(baseline)
    ideal = np.asarray(params["U"], dtype=np.float64)
    ideal /= np.linalg.norm(ideal, axis=2, keepdims=True)
    with np.load(baseline, allow_pickle=False) as archive:
        tree = np.asarray(archive["tree_edges"], dtype=np.int64)
    value = (baseline, params, inputs, ideal, tree)
    _BUILD_CACHE[key] = value
    return value


def _profile_settings(profile: str, brot: int) -> dict[str, Any]:
    profiles: dict[str, dict[int, dict[str, Any]]] = {
        "fast": {
            b: {
                "projector_radii": (1,),
                "global_iters": 12 if b <= 10 else 0,
                "exact_prefit_iters": 8 if b <= 10 else 0,
                "one_body_passes": 1,
                "lambda_blend_baseline": 0.0,
            }
            for b in range(8, 13)
        },
        "balanced": {
            8: {"projector_radii": (1, 2), "global_iters": 20, "exact_prefit_iters": 12, "one_body_passes": 1, "lambda_blend_baseline": 0.0},
            9: {"projector_radii": (1, 2, 2), "global_iters": 40, "exact_prefit_iters": 16, "one_body_passes": 2, "lambda_blend_baseline": 0.0},
            10: {"projector_radii": (1, 2, 2, 2), "global_iters": 60, "exact_prefit_iters": 16, "one_body_passes": 1, "lambda_blend_baseline": 0.30},
            11: {"projector_radii": (1, 2), "global_iters": 0, "exact_prefit_iters": 0, "one_body_passes": 1, "lambda_blend_baseline": 0.0},
            12: {"projector_radii": (1,), "global_iters": 0, "exact_prefit_iters": 0, "one_body_passes": 1, "lambda_blend_baseline": 0.0},
        },
        "thorough": {
            8: {"projector_radii": (1, 2, 2), "global_iters": 50, "exact_prefit_iters": 24, "one_body_passes": 2, "lambda_blend_baseline": 0.0},
            9: {"projector_radii": (1, 2, 2, 2, 2), "global_iters": 80, "exact_prefit_iters": 24, "one_body_passes": 2, "lambda_blend_baseline": 0.0},
            10: {"projector_radii": (1, 2, 2, 2, 2), "global_iters": 100, "exact_prefit_iters": 24, "one_body_passes": 2, "lambda_blend_baseline": 0.30},
            11: {"projector_radii": (1, 2, 2), "global_iters": 16, "exact_prefit_iters": 16, "one_body_passes": 2, "lambda_blend_baseline": 0.0},
            12: {"projector_radii": (1, 2), "global_iters": 12, "exact_prefit_iters": 16, "one_body_passes": 1, "lambda_blend_baseline": 0.0},
        },
    }
    if profile not in profiles:
        raise ValueError(f"unknown profile {profile!r}; choose fast, balanced, or thorough")
    if int(brot) not in profiles[profile]:
        raise ValueError("build_table supports brot 8 through 12")
    return profiles[profile][int(brot)]


def _one_body_words(
    inputs: Any,
    two_body_vectors: FloatArray,
    weights: npt.ArrayLike,
    native_offsets: npt.ArrayLike,
    tree_edges: IntArray,
    brot: int,
    passes: int,
) -> IntArray:
    factors = reconstruct_x(two_body_vectors, weights)
    eigenvalues, eigenvectors = h1_prime_eigensystem(
        inputs.ref["h1_thc"],
        inputs.S,
        inputs.beta_1,
        inputs.ref["electrons"],
        native_offsets,
        factors,
    )
    words = quantize_vectors(eigenvectors, tree_edges, brot, radius=2)
    return refine_projector_group(
        words,
        eigenvectors,
        eigenvalues,
        tree_edges,
        brot,
        radius=2,
        passes=passes,
    )


def build_table(data_dir: str | Path, brot: int, profile: str = "balanced") -> dict[str, Any]:
    """Build one deterministic best-known DFTHC-SOS word/weight table.

    Parameters
    ----------
    data_dir:
        Competition-data root containing ``verifiers/`` and
        ``sample_submission/``.  No data is copied into the repository.
    brot:
        Angle word width, currently 8 through 12.
    profile:
        ``"fast"`` (generator smoke path), ``"balanced"`` (all widths in
        under roughly ten minutes on MS-A2), or ``"thorough"`` (research).

    Returns the exact arrays a generator needs: ``words``, ``tree_edges``,
    float32 submitted ``W`` and ``H2_I``, official ``metrics``, and diagnostic
    no-refit metrics/runtime.  All optimization counts and candidate orders are
    fixed; there is no random state.
    """
    started = time.perf_counter()
    brot = int(brot)
    settings = _profile_settings(profile, brot)
    baseline, _, inputs, ideal, tree = _build_inputs(data_dir)
    verifier_root = Path(data_dir).expanduser().resolve() / "verifiers"

    target_weights = np.asarray(inputs.w, dtype=np.float64)
    prefit_iters = int(settings["exact_prefit_iters"])
    if prefit_iters:
        cache_key = (str(baseline), prefit_iters)
        if cache_key not in _EXACT_WEIGHT_CACHE:
            exact_fit = refit_weights_global(
                ideal,
                target_weights,
                inputs.S,
                inputs.ref["tei"],
                maxiter=prefit_iters,
                ridge=1e-11,
                anchor=target_weights,
            )
            _EXACT_WEIGHT_CACHE[cache_key] = exact_fit.weights
        target_weights = np.asarray(_EXACT_WEIGHT_CACHE[cache_key], dtype=np.float64)

    two_words = quantize_vectors(
        ideal.reshape(-1, ideal.shape[-1]), tree, brot, radius=2
    ).reshape(ideal.shape[0], ideal.shape[1], ideal.shape[2] - 1)
    for radius in settings["projector_radii"]:
        for rho in range(ideal.shape[0]):
            two_words[rho] = refine_projector_group(
                two_words[rho],
                ideal[rho],
                target_weights[rho],
                tree,
                brot,
                radius=int(radius),
                passes=1,
            )
    two_vectors = words_to_vectors(
        two_words.reshape(-1, two_words.shape[-1]), tree, brot
    ).reshape(ideal.shape)

    # A like-for-like result with the submitted baseline weights.
    no_refit_one = _one_body_words(
        inputs, two_vectors, inputs.w, inputs.W, tree, brot, int(settings["one_body_passes"])
    )
    no_refit_words = np.vstack((no_refit_one, two_words.reshape(-1, two_words.shape[-1])))
    metrics_without_refit = evaluate(
        baseline, no_refit_words, tree, brot, verifier_root=verifier_root
    )

    fitted = refit_weights(ideal, two_vectors, target_weights, rcond=1e-9)
    global_iters = int(settings["global_iters"])
    if global_iters:
        fitted = refit_weights_global(
            two_vectors,
            fitted,
            inputs.S,
            inputs.ref["tei"],
            maxiter=global_iters,
            ridge=1e-11,
            anchor=fitted,
        ).weights
    blend = float(settings["lambda_blend_baseline"])
    if blend:
        # Once error_2 has margin, move deterministically back toward the
        # lower-lambda baseline point until the profile's fixed tradeoff.
        fitted = (1.0 - blend) * np.asarray(fitted, dtype=np.float32).astype(np.float64)
        fitted += blend * np.asarray(inputs.w, dtype=np.float64)

    stored_weights, _, actual_offsets = round_submitted_weights(fitted, inputs.W)
    factors = reconstruct_x(two_vectors, stored_weights)
    offset_fit = refit_identity_offsets(
        factors,
        stored_weights,
        actual_offsets,
        inputs.ref["h1_thc"],
        inputs.S,
        inputs.beta_1,
        inputs.ref["electrons"],
        inputs.ref["ecore"],
        inputs.energy_upper,
        target_gap=3.922,
        maxiter=30,
        polish_steps=48,
    )
    stored_weights, stored_h2_i, actual_offsets = round_submitted_weights(
        stored_weights, offset_fit.offsets
    )
    one_words = _one_body_words(
        inputs,
        two_vectors,
        stored_weights,
        actual_offsets,
        tree,
        brot,
        int(settings["one_body_passes"]),
    )
    words = np.vstack((one_words, two_words.reshape(-1, two_words.shape[-1]))).astype(
        np.int64, copy=False
    )
    metrics = evaluate(
        baseline,
        words,
        tree,
        brot,
        weights=stored_weights,
        identity_offsets=offset_fit.offsets,
        verifier_root=verifier_root,
    )
    feasible = bool(
        metrics["error_1"] <= 0.0195
        and metrics["error_2"] <= 0.0195
        and metrics["E_gap"] >= 3.9200
        and metrics["Lambda"] > 49.0
    )
    return {
        "words": words,
        "tree_edges": np.asarray(tree, dtype=np.int64),
        "W": np.asarray(stored_weights, dtype=np.float32),
        "H2_I": np.asarray(stored_h2_i, dtype=np.float32),
        "metrics": metrics,
        "metrics_without_refit": metrics_without_refit,
        "feasible": feasible,
        "brot": brot,
        "profile": profile,
        "runtime_s": float(time.perf_counter() - started),
    }


__all__ = [
    "GlobalWeightFit",
    "GlobalWordFit",
    "OffsetFit",
    "angles_to_vectors",
    "angles_to_words",
    "build_table",
    "evaluate",
    "h1_prime_eigensystem",
    "load_factorization_arrays",
    "log_depth_tree",
    "magnitude_order",
    "path_tree",
    "projector_loss",
    "projector_reconstruction_loss",
    "quantize_vectors",
    "reconstruct_x",
    "refine_projector_group",
    "refine_words_global_error",
    "refit_identity_offsets",
    "refit_weights",
    "refit_weights_global",
    "round_submitted_weights",
    "save_candidate",
    "star_tree",
    "two_body_error_and_gradient",
    "validate_tree",
    "vectors_to_angles",
    "words_to_vectors",
]
