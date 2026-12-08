"""Small, data-free tests for the DFTHC-SOS angle-word research helpers."""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from vqcc import dfthcsos_words as words
from vqcc.dfthcsos_words import (
    _angle_gradient,
    angles_to_vectors,
    angles_to_words,
    load_factorization_arrays,
    log_depth_tree,
    orthogonal_gauge_polish,
    path_tree,
    progressive_quantize_factorization,
    projector_loss,
    projector_reconstruction_loss,
    quantize_vectors,
    reconstruct_x,
    refine_projector_group,
    refit_weights,
    round_submitted_weights,
    vectors_to_angles,
    words_to_vectors,
)


class FeasibleGuardTest(unittest.TestCase):
    """The ``feasible`` flag's limits, on synthetic metrics (no competition data)."""

    OK = {"error_1": 0.0122, "error_2": 0.01994, "E_gap": 3.9201, "Lambda": 287.0}

    def test_constants_are_pinned(self):
        self.assertEqual(words.ERROR1_FEASIBLE_LIMIT, 0.0195)
        self.assertEqual(words.ERROR2_FEASIBLE_LIMIT, 0.01995)
        self.assertEqual(words.E_GAP_FEASIBLE_FLOOR, 3.9200)
        self.assertEqual(words.LAMBDA_FEASIBLE_FLOOR, 49.0)

    def test_error_2_boundary(self):
        for value, expected in ((0.01993, True), (0.01995, True), (0.019951, False),
                                (0.01997, False), (0.0201, False), (float("nan"), False)):
            with self.subTest(error_2=value):
                self.assertIs(words.is_feasible({**self.OK, "error_2": value}), expected)

    def test_other_limits_are_unchanged(self):
        for key, value, expected in (("error_1", 0.0195, True), ("error_1", 0.01972, False),
                                     ("E_gap", 3.9200, True), ("E_gap", 3.9199, False),
                                     ("Lambda", 49.0, False), ("Lambda", 49.001, True)):
            with self.subTest(**{key: value}):
                self.assertIs(words.is_feasible({**self.OK, key: value}), expected)

    def test_both_table_builders_use_it(self):
        for builder in (words._build_factorization_table, words._build_baseline_table):
            self.assertIn("feasible = is_feasible(metrics)", inspect.getsource(builder))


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

    def test_shape_generic_research_and_submission_coordinates(self) -> None:
        rng = np.random.default_rng(424242)
        vectors = rng.normal(size=(2, 3, 7))
        weights = rng.normal(size=(2, 3, 4))
        offsets = rng.normal(size=(2, 4))
        research = load_factorization_arrays(
            {"U": vectors, "w": weights, "Woff": offsets}
        )
        self.assertEqual(research["U"].shape, (2, 3, 7))
        self.assertEqual(research["W"].shape, (2, 3, 4))
        self.assertEqual(research["H2_I"].shape, (2, 4))
        self.assertEqual(research["W"].dtype, np.float32)
        recovered = research["H2_I"].astype(np.float64) - np.sum(
            research["W"].astype(np.float64), axis=1
        )
        # H2_I itself is float32, so recovered native offsets agree to its ulp.
        np.testing.assert_allclose(recovered, offsets, atol=2e-6, rtol=0.0)

        submission = load_factorization_arrays(
            {key: research[key] for key in ("U", "W", "H2_I")}
        )
        np.testing.assert_array_equal(submission["W"], research["W"])
        np.testing.assert_array_equal(submission["H2_I"], research["H2_I"])

    def test_angle_pullback_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(123456)
        tree = log_depth_tree(6)
        angles = rng.uniform(-0.8, 0.8, size=(4, 5))
        decoded = angles_to_vectors(angles, tree)
        final_gradient = rng.normal(size=decoded.shape)
        analytic = _angle_gradient(angles, tree, decoded, final_gradient)
        numerical = np.empty_like(angles)
        step = 2e-7
        for row in range(angles.shape[0]):
            for column in range(angles.shape[1]):
                plus, minus = angles.copy(), angles.copy()
                plus[row, column] += step
                minus[row, column] -= step
                f_plus = float(np.sum(angles_to_vectors(plus, tree) * final_gradient))
                f_minus = float(np.sum(angles_to_vectors(minus, tree) * final_gradient))
                numerical[row, column] = (f_plus - f_minus) / (2.0 * step)
        np.testing.assert_allclose(analytic, numerical, atol=2e-8, rtol=2e-8)

    def test_progressive_quantizer_accepts_tiny_nonbaseline_shape(self) -> None:
        rng = np.random.default_rng(20261203)
        vectors = rng.normal(size=(2, 3, 5))
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        weights = rng.normal(scale=0.15, size=(2, 3, 2))
        factors = reconstruct_x(vectors, weights).reshape(-1, 5, 5)
        tei = np.einsum("ipq,irs->pqrs", factors, factors, optimize=True)
        result = progressive_quantize_factorization(
            vectors,
            weights,
            log_depth_tree(5),
            6,
            np.zeros((5, 5)),
            tei,
            stages=3,
            refit_iterations=1,
        )
        self.assertEqual(result.words.shape, (2, 3, 4))
        self.assertEqual(result.weights.shape, (2, 3, 2))
        self.assertTrue(np.isfinite(result.error_2))
        self.assertGreaterEqual(result.stages, 1)

    def test_progressive_freeze_zero_keeps_sparse_star_words_zero(self) -> None:
        from vqcc.dfthcsos_words import star_tree

        rng = np.random.default_rng(20261204)
        vectors = rng.normal(size=(2, 3, 5))
        vectors[:, :, [2, 4]] = 0.0
        vectors[..., 0] = np.abs(vectors[..., 0]) + 0.1
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        weights = rng.normal(scale=0.15, size=(2, 3, 2))
        factors = reconstruct_x(vectors, weights).reshape(-1, 5, 5)
        tei = np.einsum("ipq,irs->pqrs", factors, factors, optimize=True)
        tei += 1e-3 * rng.normal(size=tei.shape)  # not exactly representable: refits move angles
        common = dict(stages=2, refit_iterations=3)
        free = progressive_quantize_factorization(
            vectors, weights, star_tree(5), 6, np.zeros((5, 5)), tei, **common)
        frozen = progressive_quantize_factorization(
            vectors, weights, star_tree(5), 6, np.zeros((5, 5)), tei, freeze_zero_tol=1e-12,
            **common)
        self.assertTrue(np.all(frozen.words[:, :, [1, 3]] == 0))
        self.assertEqual(free.words.shape, frozen.words.shape)

    def test_column_gauge_preserves_reconstruction_and_lowers_lcu_norm(self) -> None:
        rng = np.random.default_rng(10101)
        vectors = rng.normal(size=(2, 4, 6))
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        weights = rng.normal(size=(2, 4, 3))
        offsets = rng.normal(size=(2, 3))
        before_x = reconstruct_x(vectors, weights)
        before_h2 = np.einsum("abpq,abst->pqst", before_x, before_x, optimize=True)
        before_h1 = np.einsum("rc,rcpq->pq", offsets, before_x, optimize=True)
        before_terms = np.sum(np.abs(weights), axis=1) + np.abs(
            offsets + np.sum(weights, axis=1)
        )
        before_lcu = 0.25 * float(np.sum(before_terms * before_terms))

        polished = orthogonal_gauge_polish(weights, offsets, max_sweeps=1)
        after_x = reconstruct_x(vectors, polished.weights)
        after_h2 = np.einsum("abpq,abst->pqst", after_x, after_x, optimize=True)
        after_h1 = np.einsum("rc,rcpq->pq", polished.offsets, after_x, optimize=True)
        np.testing.assert_allclose(after_h2, before_h2, atol=2e-11, rtol=2e-11)
        np.testing.assert_allclose(after_h1, before_h1, atol=2e-11, rtol=2e-11)
        self.assertLessEqual(polished.lambda_h2, before_lcu + 1e-12)


if __name__ == "__main__":
    unittest.main()
