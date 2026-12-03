"""Small, data-free tests for the DFTHC-SOS angle-word research helpers."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc.dfthcsos_words import (
    angles_to_words,
    log_depth_tree,
    path_tree,
    projector_loss,
    projector_reconstruction_loss,
    quantize_vectors,
    refine_projector_group,
    refit_weights,
    round_submitted_weights,
    vectors_to_angles,
    words_to_vectors,
)


class DfthcsosWordsTest(unittest.TestCase):
    def test_vectors_angles_round_trip_on_two_tree_shapes(self) -> None:
        rng = np.random.default_rng(1729)
        vectors = rng.normal(size=(12, 11))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        for tree in (path_tree(11), log_depth_tree(11)):
            angles = vectors_to_angles(vectors, tree)
            # Very high precision word decoding also checks negative-angle wrap.
            words = angles_to_words(angles, 40)
            decoded = words_to_vectors(words, tree, 40)
            overlaps = np.abs(np.sum(vectors * decoded, axis=1))
            np.testing.assert_allclose(overlaps, 1.0, atol=2e-11, rtol=0.0)

    def test_error_aware_quantizer_never_worse_than_nearest(self) -> None:
        rng = np.random.default_rng(8675309)
        vectors = rng.normal(size=(24, 13))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        tree = log_depth_tree(13)
        nearest = angles_to_words(vectors_to_angles(vectors, tree), 5)
        improved = quantize_vectors(vectors, tree, 5, radius=2)
        nearest_vectors = words_to_vectors(nearest, tree, 5)
        improved_vectors = words_to_vectors(improved, tree, 5)
        for target, before, after in zip(
            vectors, nearest_vectors, improved_vectors, strict=True
        ):
            self.assertLessEqual(
                projector_loss(target, after),
                projector_loss(target, before) + 2e-14,
            )

    def test_custom_synthetic_objective_never_worse_than_nearest(self) -> None:
        vector = np.array([[0.17, -0.23, 0.51, 0.31, -0.73, 0.12]])
        vector /= np.linalg.norm(vector, axis=1, keepdims=True)
        tree = path_tree(vector.shape[1])

        def weighted_error(target: np.ndarray, decoded: np.ndarray) -> float:
            weights = np.arange(1.0, len(target) + 1.0)
            return float(np.sum(weights * np.square(target - decoded)))

        nearest = angles_to_words(vectors_to_angles(vector, tree), 4)
        improved = quantize_vectors(
            vector,
            tree,
            4,
            radius=2,
            passes=2,
            objective=weighted_error,
            try_global_sign=False,
        )
        before = words_to_vectors(nearest, tree, 4)[0]
        after = words_to_vectors(improved, tree, 4)[0]
        self.assertLessEqual(weighted_error(vector[0], after), weighted_error(vector[0], before))

    def test_projector_gram_weight_refit_reduces_synthetic_loss(self) -> None:
        rng = np.random.default_rng(314159)
        ideal = rng.normal(size=(2, 5, 7))
        ideal /= np.linalg.norm(ideal, axis=2, keepdims=True)
        perturbed = ideal + 0.04 * rng.normal(size=ideal.shape)
        perturbed /= np.linalg.norm(perturbed, axis=2, keepdims=True)
        weights = rng.normal(size=(2, 5, 3))
        fitted = refit_weights(ideal, perturbed, weights, rcond=1e-12)
        for rho in range(2):
            before = projector_reconstruction_loss(
                perturbed[rho], ideal[rho], weights[rho]
            )
            after = projector_reconstruction_loss(
                perturbed[rho], ideal[rho], fitted[rho]
            )
            self.assertLessEqual(after, before + 1e-11)

    def test_coupled_word_refinement_is_monotone(self) -> None:
        rng = np.random.default_rng(271828)
        ideal = rng.normal(size=(6, 8))
        ideal /= np.linalg.norm(ideal, axis=1, keepdims=True)
        coefficients = rng.normal(size=(6, 4))
        tree = log_depth_tree(8)
        words = quantize_vectors(ideal, tree, 4, radius=1)
        before_vectors = words_to_vectors(words, tree, 4)
        before = projector_reconstruction_loss(before_vectors, ideal, coefficients)
        refined = refine_projector_group(
            words, ideal, coefficients, tree, 4, radius=2, passes=2
        )
        after_vectors = words_to_vectors(refined, tree, 4)
        after = projector_reconstruction_loss(after_vectors, ideal, coefficients)
        self.assertLessEqual(after, before + 1e-11)

    def test_float32_submission_round_trip_matches_verifier_native_offset(self) -> None:
        rng = np.random.default_rng(1618033)
        weights = rng.normal(size=(2, 3, 4))
        offsets = rng.normal(size=(2, 4))
        stored_w, stored_h2_i, recovered = round_submitted_weights(weights, offsets)
        self.assertEqual(stored_w.dtype, np.float32)
        self.assertEqual(stored_h2_i.dtype, np.float32)
        expected = stored_h2_i.astype(np.float64) - np.sum(
            stored_w.astype(np.float64), axis=1
        )
        np.testing.assert_array_equal(recovered, expected)


if __name__ == "__main__":
    unittest.main()
