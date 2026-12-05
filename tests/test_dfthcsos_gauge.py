"""vqcc/dfthcsos_gauge.py: global per-group orthogonal column gauge (data-free)."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc.dfthcsos_gauge import (
    global_gauge_polish,
    group_matrix,
    group_value,
    lambda_h2,
    optimize_group,
    random_orthogonal,
)
from vqcc.dfthcsos_words import _lambda_h2, reconstruct_x

FAST = dict(eps_schedule=(1e-2, 1e-4, 1e-6), rounds=2, iters=15)


def _problem(seed=7, r=3, b=6, c=4, n=5):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(r, b, n))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    return vectors, rng.normal(size=(r, b, c)), rng.normal(size=(r, c))


class GaugeTests(unittest.TestCase):
    def test_lambda_h2_matches_words_module_and_group_sum(self):
        _, w, off = _problem()
        total = lambda_h2(w, off)
        self.assertAlmostEqual(total, _lambda_h2(w, off), places=12)
        eye = np.eye(w.shape[2])
        self.assertAlmostEqual(
            total, sum(group_value(group_matrix(w[r], off[r]), eye) for r in range(w.shape[0])),
            places=12)

    def test_rotation_preserves_x_tensors_and_one_body_offsets(self):
        vectors, w, off = _problem()
        fit = global_gauge_polish(w, off, starts=2, jacobi_sweeps=1, **FAST)
        self.assertTrue(fit.improved)
        x0, x1 = reconstruct_x(vectors, w), reconstruct_x(vectors, fit.weights)
        np.testing.assert_allclose(np.einsum("rcpq,rcst->pqst", x1, x1),
                                   np.einsum("rcpq,rcst->pqst", x0, x0), atol=1e-11)
        np.testing.assert_allclose(np.einsum("rc,rcpq->pq", fit.offsets, x1),
                                   np.einsum("rc,rcpq->pq", off, x0), atol=1e-11)
        # per group too (the gauge never mixes groups)
        np.testing.assert_allclose(np.einsum("rcpq,rcst->rpqst", x1, x1),
                                   np.einsum("rcpq,rcst->rpqst", x0, x0), atol=1e-11)
        self.assertAlmostEqual(fit.lambda_h2, lambda_h2(fit.weights, fit.offsets), places=10)

    def test_monotone_non_increase_per_group_and_total(self):
        _, w, off = _problem(seed=11, r=4)
        fit = global_gauge_polish(w, off, starts=3, jacobi_sweeps=0, **FAST)
        self.assertLess(fit.lambda_h2, fit.lambda_h2_input)
        for r in range(w.shape[0]):
            self.assertLessEqual(lambda_h2(fit.weights[r:r + 1], fit.offsets[r:r + 1]),
                                 lambda_h2(w[r:r + 1], off[r:r + 1]) + 1e-12)
        more = global_gauge_polish(w, off, starts=5, jacobi_sweeps=0, **FAST)
        self.assertLessEqual(more.lambda_h2, fit.lambda_h2 + 1e-12)  # starts are nested
        m = group_matrix(w[0], off[0])
        q = optimize_group(m, np.eye(w.shape[2]), **FAST)
        np.testing.assert_allclose(q.T @ q, np.eye(w.shape[2]), atol=1e-12)
        self.assertLessEqual(group_value(m, q), group_value(m, np.eye(w.shape[2])) + 1e-12)

    def test_deterministic(self):
        _, w, off = _problem(seed=5)
        a = global_gauge_polish(w, off, starts=3, seed=4, jacobi_sweeps=1, **FAST)
        b = global_gauge_polish(w, off, starts=3, seed=4, jacobi_sweeps=1, **FAST)
        np.testing.assert_array_equal(a.weights, b.weights)
        np.testing.assert_array_equal(a.offsets, b.offsets)
        self.assertEqual(a.group_start, b.group_start)
        np.testing.assert_array_equal(random_orthogonal(4, np.random.default_rng([0, 1, 2])),
                                      random_orthogonal(4, np.random.default_rng([0, 1, 2])))

    def test_fallback_returns_the_input(self):
        _, w, off = _problem(seed=3)
        floor = global_gauge_polish(w, off, starts=1, min_lambda_h2=1e9, **FAST)
        self.assertFalse(floor.improved)
        self.assertIn("floor", floor.reason)
        np.testing.assert_array_equal(floor.weights, w)
        np.testing.assert_array_equal(floor.offsets, off)
        self.assertEqual(floor.lambda_h2, lambda_h2(w, off))
        # an optimum (a single column: the only gauge is a sign) cannot improve
        w1, off1 = w[:, :, :1], off[:, :1]
        same = global_gauge_polish(w1, off1, starts=2, **FAST)
        self.assertFalse(same.improved)
        np.testing.assert_array_equal(same.weights, w1)
        with self.assertRaises(ValueError):
            global_gauge_polish(w, off[:, :2])


if __name__ == "__main__":
    unittest.main()
