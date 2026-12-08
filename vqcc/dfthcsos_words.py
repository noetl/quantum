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
few ulps, but acceptance decisions use explicit margins under the 20 mHa limits: 0.5 mHa for
error_1 and 0.05 mHa for error_2 (:data:`ERROR1_FEASIBLE_LIMIT`, :data:`ERROR2_FEASIBLE_LIMIT`).

The compressed path independently implements two published strategy
descriptions, with credit as requested by their authors: progressive word
freezing with a continuous refit after every stage (Ahmed Berat Ozer), and a
per-group orthogonal column gauge (manwithacat / James Barlow, crediting Alex
Chilton and haideptry). No competitor implementation or artifact is used.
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
from scipy.optimize import minimize, minimize_scalar


FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Objective = Callable[[FloatArray, FloatArray], float]

FACTORIZATION_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
_CORE_FACTORIZATION_KEYS = ("U", "W", "H2_I")


# Limits of a table's own ``feasible`` flag, in Hartree.  The competition rejects error_1 or
# error_2 above 0.020 Ha.
ERROR1_FEASIBLE_LIMIT = 0.0195
# error_2: 0.0195 -> 0.01975 for the C=36 table (19.71997 mHa), then 0.01975 -> 0.01995 for its
# lambda_eff refit "G94" (19.93994 mHa).  The verifier's error_2 is deterministic: a float64
# Frobenius norm of fixed arithmetic on the submitted words, weights and tree and the
# sha256-checked FCIDUMP / fixed shifts, independent of the salt, with no eigh/SVD and no runtime
# float32.  Two Codex determinism gates of 2026-12-07 (tasks/dfthcsos/README.md) both gave
# DETERMINISTIC-SAFE with a numerical envelope of about 1e-4 mHa; the second one justified this
# value.  The true limit is 0.020; the 0.05 mHa guard band is 500 times the envelope.  This covers
# re-evaluating the same table bytes only: a refitted or regenerated table is a new table and must
# be verified.
ERROR2_FEASIBLE_LIMIT = 0.01995
E_GAP_FEASIBLE_FLOOR = 3.9200  # competition floor 3.914898
LAMBDA_FEASIBLE_FLOOR = 49.0  # strict, as the competition's Lambda > 49


def is_feasible(metrics: Mapping[str, float]) -> bool:
    """The ``feasible`` flag of a built table: the competition limits with the margins above."""
    return bool(
        metrics["error_1"] <= ERROR1_FEASIBLE_LIMIT
        and metrics["error_2"] <= ERROR2_FEASIBLE_LIMIT
        and metrics["E_gap"] >= E_GAP_FEASIBLE_FLOOR
        and metrics["Lambda"] > LAMBDA_FEASIBLE_FLOOR
    )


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
class ProgressiveFit:
    """Result of :func:`progressive_quantize_factorization`."""

    words: IntArray
    weights: FloatArray
    error_2: float
    stages: int
    iterations: int
    evaluations: int


def _angle_gradient(
    theta_over_pi: FloatArray,
    tree_edges: IntArray,
    decoded_vectors: FloatArray,
    vector_gradient: FloatArray,
) -> FloatArray:
    """Pull a final-vector gradient back to all Givens angles.

    Reversing the tree rotations reconstructs each prefix state on demand, so
    this uses ``O(rows * N)`` memory rather than retaining every prefix.
    """
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    state = np.asarray(decoded_vectors, dtype=np.float64).copy()
    adjoint = np.asarray(vector_gradient, dtype=np.float64).copy()
    if angles.ndim != 2 or state.shape != (angles.shape[0], angles.shape[1] + 1):
        raise ValueError("incompatible angles and decoded_vectors")
    if adjoint.shape != state.shape:
        raise ValueError("vector_gradient must match decoded_vectors")
    gradient = np.empty_like(angles)
    for k in range(angles.shape[1] - 1, -1, -1):
        parent, child = tree_edges[k]
        theta = np.pi * angles[:, k]
        cosine, sine = np.cos(theta), np.sin(theta)
        out_parent = state[:, parent].copy()
        out_child = state[:, child].copy()
        in_parent = cosine * out_parent + sine * out_child
        in_child = -sine * out_parent + cosine * out_child
        gradient[:, k] = np.pi * (
            adjoint[:, parent] * (-sine * in_parent - cosine * in_child)
            + adjoint[:, child] * (cosine * in_parent - sine * in_child)
        )
        adjoint_parent = adjoint[:, parent].copy()
        adjoint_child = adjoint[:, child].copy()
        adjoint[:, parent] = cosine * adjoint_parent + sine * adjoint_child
        adjoint[:, child] = -sine * adjoint_parent + cosine * adjoint_child
        state[:, parent] = in_parent
        state[:, child] = in_child
    return gradient


def _angle_amplitudes(
    theta_over_pi: FloatArray,
    tree_edges: IntArray,
    decoded_vectors: FloatArray,
) -> FloatArray:
    """Norm of each angle's local vector derivative, before its suffix."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    state = np.asarray(decoded_vectors, dtype=np.float64).copy()
    amplitudes = np.empty_like(angles)
    for k in range(angles.shape[1] - 1, -1, -1):
        parent, child = tree_edges[k]
        theta = np.pi * angles[:, k]
        cosine, sine = np.cos(theta), np.sin(theta)
        out_parent = state[:, parent].copy()
        out_child = state[:, child].copy()
        in_parent = cosine * out_parent + sine * out_child
        in_child = -sine * out_parent + cosine * out_child
        amplitudes[:, k] = np.hypot(in_parent, in_child)
        state[:, parent] = in_parent
        state[:, child] = in_child
    return amplitudes


def _refit_unfrozen_angles_and_weights(
    theta_over_pi: FloatArray,
    frozen: npt.NDArray[np.bool_],
    weights: FloatArray,
    tree_edges: IntArray,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    maxiter: int,
) -> tuple[FloatArray, FloatArray, float, int, int]:
    """Jointly refit every unfrozen angle and all lowercase weights."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    fixed = np.asarray(frozen, dtype=bool)
    initial_weights = np.asarray(weights, dtype=np.float64)
    if angles.shape != fixed.shape:
        raise ValueError("theta_over_pi and frozen must have the same shape")
    active = np.flatnonzero(~fixed.ravel())
    weight_start = len(active)
    initial = np.concatenate((angles.ravel()[active], initial_weights.ravel()))
    objective_scale = 1.0e6

    def unpack(flat: FloatArray) -> tuple[FloatArray, FloatArray]:
        current_angles = angles.copy().ravel()
        current_angles[active] = flat[:weight_start]
        current_weights = flat[weight_start:].reshape(initial_weights.shape)
        return current_angles.reshape(angles.shape), current_weights

    def value_and_gradient(flat: FloatArray) -> tuple[float, FloatArray]:
        current_angles, current_weights = unpack(flat)
        flat_vectors = angles_to_vectors(current_angles, tree_edges)
        vectors = flat_vectors.reshape(
            initial_weights.shape[0], initial_weights.shape[1], flat_vectors.shape[-1]
        )
        error, weight_gradient, factor_gradient = _two_body_error_details(
            vectors, current_weights, S, tei, gradient=True
        )
        assert weight_gradient is not None and factor_gradient is not None
        symmetric_gradient = factor_gradient + np.swapaxes(factor_gradient, -1, -2)
        vector_gradient = np.einsum(
            "rbc,rcpq,rbq->rbp",
            current_weights,
            symmetric_gradient,
            vectors,
            optimize=True,
        ).reshape(flat_vectors.shape)
        angle_gradient = _angle_gradient(
            current_angles, tree_edges, flat_vectors, vector_gradient
        ).ravel()[active]
        gradient = np.concatenate((angle_gradient, weight_gradient.ravel()))
        return objective_scale * error * error, objective_scale * gradient

    initial_value, _ = value_and_gradient(initial)
    result = minimize(
        value_and_gradient,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": max(1, int(maxiter)),
            "maxcor": 3,
            "ftol": 1e-13,
            "gtol": 1e-9,
            "maxls": 12,
        },
    )
    candidate = np.asarray(result.x, dtype=np.float64)
    final_value, _ = value_and_gradient(candidate)
    if not np.isfinite(final_value) or final_value > initial_value + 1e-10:
        candidate = initial
        final_value = initial_value
    fitted_angles, fitted_weights = unpack(candidate)
    # Keep active representatives close to the principal two-turn interval;
    # this is exactly periodic and makes subsequent nearest-word deltas stable.
    fitted_angles = fitted_angles.copy()
    fitted_angles.ravel()[active] = np.mod(fitted_angles.ravel()[active] + 1.0, 2.0) - 1.0
    return (
        fitted_angles,
        fitted_weights,
        float(np.sqrt(max(0.0, final_value / objective_scale))),
        int(getattr(result, "nit", 0)),
        int(getattr(result, "nfev", 0)) + 2,
    )


def progressive_quantize_factorization(
    two_body_vectors: npt.ArrayLike,
    weights: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    S: npt.ArrayLike,
    tei: npt.ArrayLike,
    *,
    stages: int = 8,
    refit_iterations: int = 3,
    freeze_zero_tol: float | None = None,
) -> ProgressiveFit:
    """Freeze sensitive angle words in stages with a continuous joint refit.

    Sensitivity combines the pending rounding displacement, the exact local
    Givens derivative amplitude, and the 2-norm of that projector's weight
    row. At every stage the selected words are fixed exactly while all other
    continuous angles *and all weights* are refitted against true
    ``error_2``. Candidate order and iteration counts are fixed.

    ``freeze_zero_tol`` (``None``: off, the previous behaviour) freezes every angle with
    ``|theta/pi| <= freeze_zero_tol`` at word 0 before the first stage, so intended zeros
    (sparse vectors on a star tree) stay exactly zero through the refits.
    """
    ideal = np.asarray(two_body_vectors, dtype=np.float64)
    current_weights = np.asarray(weights, dtype=np.float64).copy()
    if ideal.ndim != 3 or current_weights.ndim != 3 or ideal.shape[:2] != current_weights.shape[:2]:
        raise ValueError("vectors/weights must have shapes (R, B, N)/(R, B, C)")
    ideal = ideal / np.linalg.norm(ideal, axis=2, keepdims=True)
    edges = validate_tree(tree_edges, ideal.shape[-1])
    angles = vectors_to_angles(ideal.reshape(-1, ideal.shape[-1]), edges)
    frozen = np.zeros_like(angles, dtype=bool)
    frozen_words = np.zeros_like(angles, dtype=np.int64)
    if freeze_zero_tol is not None:
        frozen = np.abs(angles) <= float(freeze_zero_tol)
        angles[frozen] = 0.0
    num_stages = max(1, min(int(stages), int((~frozen).sum()) or 1))
    batch = (int((~frozen).sum()) + num_stages - 1) // num_stages
    scale = 1 << (int(brot) - 1)
    total_iterations = 0
    total_evaluations = 0
    error = float("inf")

    for _ in range(num_stages):
        remaining = np.flatnonzero(~frozen.ravel())
        if not len(remaining):
            break
        current_words = angles_to_words(angles, int(brot))
        decoded = angles_to_vectors(angles, edges)
        amplitudes = _angle_amplitudes(angles, edges, decoded)
        displacement = np.mod(current_words / float(scale) - angles + 1.0, 2.0) - 1.0
        leverage = np.linalg.norm(current_weights, axis=2).reshape(-1, 1)
        sensitivity = np.abs(displacement) * amplitudes * leverage
        # lexsort's final key is primary: descending sensitivity, then the
        # stable flat index makes every tie deterministic.
        order = np.lexsort((remaining, -sensitivity.ravel()[remaining]))
        chosen = remaining[order[: min(batch, len(remaining))]]
        frozen.ravel()[chosen] = True
        frozen_words.ravel()[chosen] = current_words.ravel()[chosen]
        angles.ravel()[chosen] = frozen_words.ravel()[chosen] / float(scale)
        angles, current_weights, error, iterations, evaluations = (
            _refit_unfrozen_angles_and_weights(
                angles,
                frozen,
                current_weights,
                edges,
                S,
                tei,
                maxiter=refit_iterations,
            )
        )
        total_iterations += iterations
        total_evaluations += evaluations

    words = frozen_words.reshape(
        ideal.shape[0], ideal.shape[1], ideal.shape[2] - 1
    )
    return ProgressiveFit(
        words=words,
        weights=current_weights,
        error_2=error,
        stages=num_stages,
        iterations=total_iterations,
        evaluations=total_evaluations,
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


@dataclass(frozen=True)
class GaugeFit:
    """Orthogonal column-gauge polish that preserves the represented tensors."""

    weights: FloatArray
    offsets: FloatArray
    lambda_h2: float
    rotations: int
    sweeps: int


def _lambda_h2(weights: npt.ArrayLike, offsets: npt.ArrayLike) -> float:
    w = np.asarray(weights, dtype=np.float64)
    native = np.asarray(offsets, dtype=np.float64)
    if w.ndim != 3 or native.shape != (w.shape[0], w.shape[2]):
        raise ValueError("weights/offsets must have shapes (R, B, C)/(R, C)")
    submitted_identity = native + np.sum(w, axis=1)
    lcu_terms = np.sum(np.abs(w), axis=1) + np.abs(submitted_identity)
    return 0.25 * float(np.dot(lcu_terms.ravel(), lcu_terms.ravel()))


def orthogonal_gauge_polish(
    weights: npt.ArrayLike,
    offsets: npt.ArrayLike,
    *,
    min_lambda_h2: float = 0.0,
    max_sweeps: int = 1,
    grid_points: int = 25,
) -> GaugeFit:
    """Lower the two-body LCU norm by deterministic column Jacobi rotations.

    For each ``rho``, the same orthogonal rotation is applied to the ``C``
    columns of lowercase weights and native offsets. This preserves
    ``sum_c X_c tensor X_c`` and ``sum_c Woff_c X_c`` exactly in float64, so
    both reconstruction errors and the one-body spectrum are gauge invariant.
    ``min_lambda_h2`` reserves the strict official ``Lambda > 49`` margin.
    """
    polished_w = np.asarray(weights, dtype=np.float64).copy()
    polished_offsets = np.asarray(offsets, dtype=np.float64).copy()
    if polished_w.ndim != 3 or polished_offsets.shape != (
        polished_w.shape[0], polished_w.shape[2]
    ):
        raise ValueError("weights/offsets must have shapes (R, B, C)/(R, C)")
    points = max(5, int(grid_points) | 1)
    total = _lambda_h2(polished_w, polished_offsets)
    minimum = max(0.0, float(min_lambda_h2))
    rotations = 0
    completed_sweeps = 0

    for _ in range(max(0, int(max_sweeps))):
        changed = False
        for rho in range(polished_w.shape[0]):
            for left in range(polished_w.shape[2] - 1):
                for right in range(left + 1, polished_w.shape[2]):
                    left_w = polished_w[rho, :, left].copy()
                    right_w = polished_w[rho, :, right].copy()
                    left_offset = float(polished_offsets[rho, left])
                    right_offset = float(polished_offsets[rho, right])

                    def pair_value(angle: float) -> float:
                        cosine, sine = np.cos(angle), np.sin(angle)
                        trial_left = cosine * left_w + sine * right_w
                        trial_right = -sine * left_w + cosine * right_w
                        trial_left_offset = cosine * left_offset + sine * right_offset
                        trial_right_offset = -sine * left_offset + cosine * right_offset
                        left_identity = trial_left_offset + float(np.sum(trial_left))
                        right_identity = trial_right_offset + float(np.sum(trial_right))
                        left_term = float(np.sum(np.abs(trial_left))) + abs(left_identity)
                        right_term = float(np.sum(np.abs(trial_right))) + abs(right_identity)
                        return 0.25 * (left_term * left_term + right_term * right_term)

                    old_pair = pair_value(0.0)
                    grid = np.linspace(-0.25 * np.pi, 0.25 * np.pi, points)
                    values = np.asarray([pair_value(float(angle)) for angle in grid])
                    feasible = total - old_pair + values >= minimum - 1e-12
                    if not np.any(feasible):
                        continue
                    feasible_values = np.where(feasible, values, np.inf)
                    best_index = int(np.argmin(feasible_values))
                    best_angle = float(grid[best_index])
                    best_pair = float(values[best_index])

                    # Refine a grid minimum when the Lambda floor is inactive.
                    low = float(grid[max(0, best_index - 1)])
                    high = float(grid[min(points - 1, best_index + 1)])
                    if low < high and total - old_pair + best_pair > minimum + 1e-7:
                        scalar = minimize_scalar(
                            pair_value,
                            bounds=(low, high),
                            method="bounded",
                            options={"xatol": 1e-10, "maxiter": 32},
                        )
                        scalar_pair = float(scalar.fun)
                        if (
                            scalar_pair < best_pair
                            and total - old_pair + scalar_pair >= minimum - 1e-12
                        ):
                            best_angle, best_pair = float(scalar.x), scalar_pair

                    if best_pair >= old_pair - 1e-13 or abs(best_angle) <= 1e-14:
                        continue
                    cosine, sine = np.cos(best_angle), np.sin(best_angle)
                    polished_w[rho, :, left] = cosine * left_w + sine * right_w
                    polished_w[rho, :, right] = -sine * left_w + cosine * right_w
                    polished_offsets[rho, left] = cosine * left_offset + sine * right_offset
                    polished_offsets[rho, right] = -sine * left_offset + cosine * right_offset
                    total += best_pair - old_pair
                    rotations += 1
                    changed = True
        completed_sweeps += 1
        if not changed:
            break
    return GaugeFit(
        weights=polished_w,
        offsets=polished_offsets,
        lambda_h2=float(total),
        rotations=rotations,
        sweeps=completed_sweeps,
    )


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
    """Load either research or submission factorization coordinates.

    Research checkpoints use ``U, w, Woff``, where ``Woff`` is the native
    identity offset. Submission archives instead use ``U, W, H2_I``, where
    uppercase ``W`` is lowercase :math:`w` and
    ``H2_I = Woff + sum_b(w)``. The returned dictionary always uses the
    submission names. ``H1_I`` and ``Hsym_lower`` are copied when present;
    callers that only evaluate angle words may fill them with placeholders,
    because the official verifier replaces both with its fixed shifts.

    Arrays are copied and pickle loading is never enabled. This routine is
    deliberately shape-generic in ``(R, B, C)``.
    """
    if isinstance(factorization, Mapping):
        raw = {str(key): np.array(value) for key, value in factorization.items()}
        source = "factorization"
    else:
        path = Path(factorization)
        with np.load(path, allow_pickle=False) as archive:
            raw = {key: np.array(archive[key]) for key in archive.files}
        source = str(path)

    if "U" not in raw:
        raise KeyError(f"{source} has no 'U' entry")
    research_coordinates = "w" in raw or "Woff" in raw
    if research_coordinates:
        missing = [key for key in ("w", "Woff") if key not in raw]
        if missing:
            raise KeyError(f"{source} has incomplete research coordinates; missing {missing}")
        weights = np.asarray(raw["w"])
        offsets = np.asarray(raw["Woff"])
        if weights.ndim != 3:
            raise ValueError(f"{source}: w must have shape (R, B, C)")
        if offsets.shape != (weights.shape[0], weights.shape[2]):
            raise ValueError(
                f"{source}: Woff shape {offsets.shape} != {(weights.shape[0], weights.shape[2])}"
            )
        # Sum the rounded lowercase weights, exactly as native_inputs will
        # when it recovers the native identity offset from submitted arrays.
        stored_weights = np.asarray(weights, dtype=np.float32)
        stored_sum = np.sum(np.asarray(stored_weights, dtype=np.float64), axis=1)
        params = {
            "U": np.array(raw["U"]),
            "W": stored_weights,
            "H2_I": np.asarray(
                np.asarray(offsets, dtype=np.float64) + stored_sum, dtype=np.float32
            ),
            # Retain the continuous research coordinates for build_table's
            # optimizer. _complete_submission_arrays deliberately drops them
            # before anything is passed to the official verifier.
            "w": np.asarray(weights, dtype=np.float64),
            "Woff": np.asarray(offsets, dtype=np.float64),
        }
    else:
        missing = [key for key in _CORE_FACTORIZATION_KEYS if key not in raw]
        if missing:
            raise KeyError(f"{source} has no {missing} entries")
        params = {key: np.array(raw[key]) for key in _CORE_FACTORIZATION_KEYS}

    u = np.asarray(params["U"])
    weights = np.asarray(params["W"])
    h2_i = np.asarray(params["H2_I"])
    if u.ndim != 3 or weights.ndim != 3 or u.shape[:2] != weights.shape[:2]:
        raise ValueError(f"{source}: U/W must have shapes (R, B, N)/(R, B, C)")
    expected_h2 = (weights.shape[0], weights.shape[2])
    if h2_i.shape != expected_h2:
        raise ValueError(f"{source}: H2_I shape {h2_i.shape} != {expected_h2}")
    if min(*u.shape, weights.shape[2]) < 1:
        raise ValueError(f"{source}: factorization dimensions must be positive")
    if not all(np.all(np.isfinite(array)) for array in (u, weights, h2_i)):
        raise ValueError(f"{source}: factorization arrays must be finite")
    if np.any(np.linalg.norm(np.asarray(u, dtype=np.float64), axis=2) == 0.0):
        raise ValueError(f"{source}: U must not contain zero vectors")
    for key in ("H1_I", "Hsym_lower"):
        if key in raw:
            params[key] = np.array(raw[key])
    return params


def _complete_submission_arrays(params: Mapping[str, npt.ArrayLike]) -> dict[str, np.ndarray]:
    """Add verifier-ignored shift placeholders to core factorization arrays."""
    completed = {key: np.array(value) for key, value in params.items()}
    num_orbitals = int(np.shape(completed["U"])[-1])
    completed.setdefault("H1_I", np.asarray(0.0, dtype=np.float32))
    completed.setdefault(
        "Hsym_lower",
        np.zeros(num_orbitals * (num_orbitals + 1) // 2, dtype=np.float32),
    )
    return {key: completed[key] for key in FACTORIZATION_KEYS}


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
    loaded_params = load_factorization_arrays(factorization)
    params = _complete_submission_arrays(loaded_params)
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
    params = _complete_submission_arrays(load_factorization_arrays(factorization))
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
    radius: int = 2,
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
    words = quantize_vectors(eigenvectors, tree_edges, brot, radius=int(radius))
    return refine_projector_group(
        words,
        eigenvectors,
        eigenvalues,
        tree_edges,
        brot,
        radius=int(radius),
        passes=passes,
    )


def _compressed_profile_settings(profile: str, brot: int) -> dict[str, Any]:
    if int(brot) not in range(8, 13):
        raise ValueError("build_table supports brot 8 through 12")
    settings = {
        "fast": {
            "stages": 4,
            "stage_iters": 1,
            "projector_radii": (1,),
            "global_iters": 10,
            "global_word_rounds": 0,
            "max_word_changes": 0,
            "gauge_sweeps": 1,
        },
        "balanced": {
            "stages": 8,
            "stage_iters": 2,
            "projector_radii": (1, 2),
            "global_iters": 24,
            "global_word_rounds": 1,
            "max_word_changes": 192,
            "gauge_sweeps": 1,
        },
        "thorough": {
            "stages": 12,
            "stage_iters": 4,
            "projector_radii": (1, 2, 2),
            "global_iters": 48,
            "global_word_rounds": 2,
            "max_word_changes": 384,
            "gauge_sweeps": 2,
        },
    }
    if profile not in settings:
        raise ValueError(f"unknown profile {profile!r}; choose fast, balanced, or thorough")
    return settings[profile]


def _build_factorization_table(
    data_dir: str | Path,
    brot: int,
    profile: str,
    factorization: str | Path | Mapping[str, npt.ArrayLike],
    tree_edges: npt.ArrayLike | None = None,
    one_body: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compressed-factorization implementation behind :func:`build_table`."""
    ob_radius, ob_passes = (2, 2 if profile != "fast" else 1) if one_body is None else (
        int(one_body[0]), int(one_body[1]))
    started = time.perf_counter()
    brot = int(brot)
    settings = _compressed_profile_settings(profile, brot)
    baseline, _, _, _, tree = _build_inputs(data_dir)
    explicit_tree = tree_edges is not None
    verifier_root = Path(data_dir).expanduser().resolve() / "verifiers"
    loaded_params = load_factorization_arrays(factorization)
    params = _complete_submission_arrays(loaded_params)

    # load_inputs supplies the fixed official shifts/reference while keeping
    # the submitted (R,B,C) lowercase weights and native identity offsets.
    verifier = importlib.import_module("dfthcsos.verify")
    inputs = verifier.load_inputs(params)
    ideal = np.asarray(params["U"], dtype=np.float64)
    ideal /= np.linalg.norm(ideal, axis=2, keepdims=True)
    if explicit_tree:
        tree = validate_tree(tree_edges, ideal.shape[-1])
        # Sign gauge (u and -u give the same projector): a non-negative root component makes
        # an exactly zero component decode to a zero word on a star tree rooted at 0.
        ideal = np.where(ideal[..., :1] < 0, -ideal, ideal)
    if ideal.shape[-1] != len(tree) + 1:
        raise ValueError(
            f"factorization has N={ideal.shape[-1]}, but the official tree has N={len(tree) + 1}"
        )
    target_weights = np.asarray(loaded_params.get("w", inputs.w), dtype=np.float64)
    target_offsets = np.asarray(loaded_params.get("Woff", inputs.W), dtype=np.float64)

    progressive = progressive_quantize_factorization(
        ideal,
        target_weights,
        tree,
        brot,
        inputs.S,
        inputs.ref["tei"],
        stages=int(settings["stages"]),
        refit_iterations=int(settings["stage_iters"]),
        freeze_zero_tol=1e-12 if explicit_tree else None,
    )
    zero_words = None
    if explicit_tree:
        zero_words = np.abs(
            vectors_to_angles(ideal.reshape(-1, ideal.shape[-1]), tree)
        ).reshape(*ideal.shape[:2], ideal.shape[-1] - 1) <= 1e-12

    def keep_zeros(candidate: IntArray) -> IntArray:
        candidate = np.asarray(candidate, dtype=np.int64)
        if zero_words is None or not zero_words.any():
            return candidate
        candidate = candidate.copy()
        candidate[zero_words] = 0
        return candidate

    def decode(two_words: IntArray) -> FloatArray:
        return words_to_vectors(
            two_words.reshape(-1, two_words.shape[-1]), tree, brot
        ).reshape(ideal.shape)

    def exact_error(vectors: FloatArray, weights: npt.ArrayLike) -> float:
        error, _ = two_body_error_and_gradient(
            vectors, weights, inputs.S, inputs.ref["tei"], gradient=False
        )
        return float(error)

    def globally_fit(
        two_words: IntArray,
        first_weights: npt.ArrayLike,
        iterations: int,
    ) -> tuple[FloatArray, FloatArray, float]:
        vectors = decode(two_words)
        initial = np.asarray(first_weights, dtype=np.float64)
        gram = refit_weights(ideal, vectors, target_weights, rcond=1e-9)
        if exact_error(vectors, gram) < exact_error(vectors, initial):
            initial = gram
        if iterations:
            initial = refit_weights_global(
                vectors,
                initial,
                inputs.S,
                inputs.ref["tei"],
                maxiter=int(iterations),
                ridge=1e-11,
                anchor=initial,
            ).weights
        stored = np.asarray(initial, dtype=np.float32)
        return vectors, stored.astype(np.float64), exact_error(vectors, stored)

    # The original projector objective remains a useful discrete local pass.
    # It is evaluated as a challenger, so it can never discard a better
    # progressive solution under the exact global error.
    projected_words = np.asarray(progressive.words, dtype=np.int64).copy()
    for radius in settings["projector_radii"]:
        for rho in range(ideal.shape[0]):
            projected_words[rho] = refine_projector_group(
                projected_words[rho],
                ideal[rho],
                target_weights[rho],
                tree,
                brot,
                radius=int(radius),
                passes=1,
            )

    projected_words = keep_zeros(projected_words)
    global_iters = int(settings["global_iters"])
    two_vectors, fitted, fitted_error = globally_fit(
        progressive.words, progressive.weights, global_iters
    )
    projected_vectors, projected_weights, projected_error = globally_fit(
        projected_words, target_weights, max(6, global_iters // 2)
    )
    if projected_error < fitted_error - 1e-12:
        two_words = projected_words
        two_vectors, fitted, fitted_error = (
            projected_vectors,
            projected_weights,
            projected_error,
        )
    else:
        two_words = np.asarray(progressive.words, dtype=np.int64)

    word_rounds = int(settings["global_word_rounds"])
    word_changes = 0
    if word_rounds:
        word_fit = refine_words_global_error(
            two_words,
            ideal,
            fitted,
            tree,
            brot,
            inputs.S,
            inputs.ref["tei"],
            radius=1,
            max_rounds=word_rounds,
            max_changes=int(settings["max_word_changes"]),
        )
        if word_fit.changes:
            word_fit = GlobalWordFit(
                words=keep_zeros(word_fit.words), error_2=word_fit.error_2,
                rounds=word_fit.rounds, changes=word_fit.changes,
            )
            trial_vectors, trial_weights, trial_error = globally_fit(
                word_fit.words, fitted, max(6, global_iters // 2)
            )
            if trial_error < fitted_error - 1e-12:
                two_words = word_fit.words
                two_vectors, fitted, fitted_error = (
                    trial_vectors,
                    trial_weights,
                    trial_error,
                )
                word_changes = word_fit.changes

    # A deterministic line polish spends error_2 margin moving back toward
    # the compressed continuous weights. The offset optimizer below evaluates
    # lambda_eff for the best LCU candidates rather than trusting the proxy.
    error_cap = 0.01935
    weight_candidates: list[FloatArray] = [np.asarray(fitted, dtype=np.float64)]
    line_candidates: list[tuple[float, float, FloatArray]] = []
    for blend in np.linspace(0.0, 1.0, 25):
        trial = np.asarray(
            (1.0 - blend) * fitted + blend * target_weights, dtype=np.float32
        ).astype(np.float64)
        error = exact_error(two_vectors, trial)
        if error <= error_cap:
            line_candidates.append((_lambda_h2(trial, target_offsets), error, trial))
    line_candidates.sort(key=lambda item: (item[0], item[1]))
    seen = {np.asarray(weight_candidates[0], dtype=np.float32).tobytes()}
    for _, _, candidate in line_candidates:
        key = np.asarray(candidate, dtype=np.float32).tobytes()
        if key not in seen:
            weight_candidates.append(candidate)
            seen.add(key)
        if len(weight_candidates) >= 3:
            break

    offset_candidates: list[
        tuple[float, FloatArray, FloatArray, npt.NDArray[np.float32], OffsetFit]
    ] = []
    for candidate in weight_candidates:
        stored_w, _, actual_offsets = round_submitted_weights(candidate, target_offsets)
        candidate_error = exact_error(two_vectors, stored_w)
        if candidate_error > max(error_cap, fitted_error + 1e-8):
            continue
        factors = reconstruct_x(two_vectors, stored_w)
        offset_fit = refit_identity_offsets(
            factors,
            stored_w,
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
        if offset_fit.E_gap >= 3.920 and offset_fit.Lambda > 49.01:
            offset_candidates.append(
                (
                    offset_fit.lambda_eff,
                    np.asarray(stored_w, dtype=np.float64),
                    np.asarray(offset_fit.offsets, dtype=np.float64),
                    stored_w,
                    offset_fit,
                )
            )
    if not offset_candidates:
        # Preserve diagnostics for an infeasible continuous input instead of
        # failing the sweep before the official evaluator reports its metrics.
        stored_w, _, actual_offsets = round_submitted_weights(fitted, target_offsets)
        factors = reconstruct_x(two_vectors, stored_w)
        offset_fit = refit_identity_offsets(
            factors,
            stored_w,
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
        offset_candidates.append(
            (
                offset_fit.lambda_eff,
                np.asarray(stored_w, dtype=np.float64),
                np.asarray(offset_fit.offsets, dtype=np.float64),
                stored_w,
                offset_fit,
            )
        )
    offset_candidates.sort(key=lambda item: item[0])
    _, pre_gauge_w, pre_gauge_offsets, _, best_offset_fit = offset_candidates[0]

    lambda_h1 = best_offset_fit.Lambda - _lambda_h2(pre_gauge_w, pre_gauge_offsets)
    gauge = orthogonal_gauge_polish(
        pre_gauge_w,
        pre_gauge_offsets,
        min_lambda_h2=max(0.0, 49.02 - lambda_h1),
        max_sweeps=int(settings["gauge_sweeps"]),
    )
    stored_weights, stored_h2_i, actual_offsets = round_submitted_weights(
        gauge.weights, gauge.offsets
    )
    gauge_error = exact_error(two_vectors, stored_weights)
    if gauge_error > max(0.01945, fitted_error + 2e-6):
        stored_weights, stored_h2_i, actual_offsets = round_submitted_weights(
            pre_gauge_w, pre_gauge_offsets
        )
        gauge = GaugeFit(
            weights=pre_gauge_w,
            offsets=pre_gauge_offsets,
            lambda_h2=_lambda_h2(pre_gauge_w, pre_gauge_offsets),
            rotations=0,
            sweeps=0,
        )

    # Diagnostic no-refit point: direct error-aware rounding of the supplied
    # continuous factorization, with its submitted scalar coordinates.
    no_refit_two_words = quantize_vectors(
        ideal.reshape(-1, ideal.shape[-1]), tree, brot, radius=2
    ).reshape(*ideal.shape[:2], ideal.shape[-1] - 1)
    no_refit_vectors = decode(no_refit_two_words)
    no_refit_one = _one_body_words(
        inputs,
        no_refit_vectors,
        inputs.w,
        inputs.W,
        tree,
        brot,
        1,
    )
    no_refit_words = np.vstack(
        (no_refit_one, no_refit_two_words.reshape(-1, no_refit_two_words.shape[-1]))
    )
    metrics_without_refit = evaluate(
        params,
        no_refit_words,
        tree,
        brot,
        verifier_root=verifier_root,
    )

    one_words = _one_body_words(
        inputs,
        two_vectors,
        stored_weights,
        actual_offsets,
        tree,
        brot,
        ob_passes,
        ob_radius,
    )
    words = np.vstack((one_words, two_words.reshape(-1, two_words.shape[-1]))).astype(
        np.int64, copy=False
    )
    metrics = evaluate(
        params,
        words,
        tree,
        brot,
        weights=stored_weights,
        identity_offsets=actual_offsets,
        verifier_root=verifier_root,
    )
    if gauge.rotations and (
        metrics["Lambda"] <= 49.0
        or metrics["E_gap"] < 3.9200
        or metrics["lambda_eff"] > best_offset_fit.lambda_eff + 1e-4
    ):
        stored_weights, stored_h2_i, actual_offsets = round_submitted_weights(
            pre_gauge_w, pre_gauge_offsets
        )
        one_words = _one_body_words(
            inputs,
            two_vectors,
            stored_weights,
            actual_offsets,
            tree,
            brot,
            ob_passes,
            ob_radius,
        )
        words = np.vstack(
            (one_words, two_words.reshape(-1, two_words.shape[-1]))
        ).astype(np.int64, copy=False)
        metrics = evaluate(
            params,
            words,
            tree,
            brot,
            weights=stored_weights,
            identity_offsets=actual_offsets,
            verifier_root=verifier_root,
        )
        gauge = GaugeFit(
            weights=pre_gauge_w,
            offsets=pre_gauge_offsets,
            lambda_h2=_lambda_h2(pre_gauge_w, pre_gauge_offsets),
            rotations=0,
            sweeps=0,
        )
    feasible = is_feasible(metrics)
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
        "shape": tuple(int(value) for value in target_weights.shape),
        "runtime_s": float(time.perf_counter() - started),
        "diagnostics": {
            "progressive_stages": progressive.stages,
            "progressive_iterations": progressive.iterations,
            "progressive_evaluations": progressive.evaluations,
            "progressive_error_2": progressive.error_2,
            "post_global_error_2": fitted_error,
            "global_word_changes": word_changes,
            "gauge_rotations": gauge.rotations,
            "gauge_sweeps": gauge.sweeps,
        },
    }


def _build_baseline_table(
    data_dir: str | Path, brot: int, profile: str = "balanced"
) -> dict[str, Any]:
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
    feasible = is_feasible(metrics)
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


def build_table(
    data_dir: str | Path,
    brot: int,
    profile: str = "balanced",
    factorization: str | Path | Mapping[str, npt.ArrayLike] | None = None,
    tree_edges: npt.ArrayLike | None = None,
    one_body: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build a deterministic angle-word table for any ``(R, B, C)`` shape.

    ``factorization=None`` retains the legacy baseline code path byte for
    byte. A supplied factorization may use either research coordinates
    ``U, w, Woff`` or submission coordinates ``U, W, H2_I``. The generic
    compressed-factorization optimizer is implemented separately so changes
    to it cannot perturb the published baseline table fingerprints.

    ``tree_edges`` (factorization path only) replaces the official baseline
    Givens tree, e.g. ``star_tree(N, order)``; the vectors are then sign
    gauged to a non-negative root component.  ``None`` keeps the previous
    behaviour (baseline tree, no gauge) byte for byte.  ``one_body=(radius,
    passes)`` (factorization path only) sets the one-body word search; ``None``
    keeps the previous ``(2, 2)`` (``fast``: ``(2, 1)``).
    """
    if factorization is None:
        if tree_edges is not None or one_body is not None:
            raise ValueError("tree_edges / one_body require a factorization")
        return _build_baseline_table(data_dir, brot, profile)
    return _build_factorization_table(
        data_dir, brot, profile, factorization, tree_edges, one_body
    )


__all__ = [
    "GaugeFit",
    "GlobalWeightFit",
    "GlobalWordFit",
    "OffsetFit",
    "ProgressiveFit",
    "angles_to_vectors",
    "angles_to_words",
    "build_table",
    "evaluate",
    "h1_prime_eigensystem",
    "load_factorization_arrays",
    "log_depth_tree",
    "magnitude_order",
    "orthogonal_gauge_polish",
    "path_tree",
    "progressive_quantize_factorization",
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
