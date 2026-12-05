"""Data-free tests of vqcc/dfthcsos_fit.py on tiny random N=5 tensors."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc import dfthcsos_fit as fit


def _setup(r=3, b=4, c=2, n=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n * n, n * n))
    m = 0.5 * (a + a.T)
    u = rng.standard_normal((r, b, n))
    w = rng.standard_normal((r, b, c))
    return m, u, w


class FitTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        m, u, w = _setup()
        model = fit.FitModel(m, 3, 4, 2)
        x = model.pack(u, w)
        f, g = model.fg(x)
        rng = np.random.default_rng(1)
        for idx in rng.choice(x.size, 12, replace=False):
            h = 1e-6
            xp, xm = x.copy(), x.copy()
            xp[idx] += h
            xm[idx] -= h
            num = (model.fg(xp)[0] - model.fg(xm)[0]) / (2 * h)
            self.assertAlmostEqual(g[idx], num, delta=1e-5 * max(1.0, abs(num)))

    def test_loss_equals_direct_frobenius(self):
        m, u, w = _setup()
        uh = u / np.linalg.norm(u, axis=2, keepdims=True)
        tot = np.zeros_like(m)
        for r in range(3):
            for c in range(2):
                x = sum(w[r, b, c] * np.outer(uh[r, b], uh[r, b]) for b in range(4)).ravel()
                tot += np.outer(x, x)
        self.assertAlmostEqual(fit.FitModel(m, 3, 4, 2).loss(u, w), np.sum((tot - m) ** 2),
                               places=8)

    def test_truncate_c_error_free_at_rank(self):
        m, u, _ = _setup(r=2, b=4, c=3)
        rng = np.random.default_rng(2)
        w = np.einsum("rbk,rkc->rbc", rng.standard_normal((2, 4, 2)),
                      rng.standard_normal((2, 2, 3)))  # rank 2 per group
        woff = rng.standard_normal((2, 3))
        w2, off2 = fit.truncate_c(w, woff, 2)
        self.assertEqual(w2.shape, (2, 4, 2))
        self.assertAlmostEqual(fit.FitModel(m, 2, 4, 3).loss(u, w),
                               fit.FitModel(m, 2, 4, 2).loss(u, w2), places=8)
        # with every column kept the gauge is a pure rotation: H2_I = Woff + w.sum(1) keeps norm
        wf, offf = fit.truncate_c(w, woff, 3)
        for g in range(2):
            self.assertAlmostEqual(np.linalg.norm(offf[g] + wf[g].sum(0)),
                                   np.linalg.norm(woff[g] + w[g].sum(0)), places=8)

    def test_drop_scores_equal_direct_loss(self):
        m, u, w = _setup()
        scores, f0 = fit.drop_scores(m, u, w)
        self.assertAlmostEqual(f0, fit.FitModel(m, 3, 4, 2).loss(u, w), places=8)
        for k in range(3):
            keep = [i for i in range(3) if i != k]
            self.assertAlmostEqual(scores[k], fit.FitModel(m, 2, 4, 2).loss(u[keep], w[keep]),
                                   places=8)

    def test_refit_does_not_increase_loss(self):
        m, u, w = _setup()
        before = fit.FitModel(m, 3, 4, 2).loss(u, w)
        u2, w2, e = fit.refit(m, u, w, 30, verbose=False)
        self.assertLess((e / 1e3) ** 2, before)
        u3, w3, e3 = fit.refit(m, u, w, 30, verbose=False, maxcor=50)  # seed setting
        self.assertLess((e3 / 1e3) ** 2, before)

    def test_packed_loss_and_gradient_equal_full(self):
        for seed, (r, b, c) in enumerate([(3, 4, 2), (2, 5, 3)]):
            m, u, w = _setup(r, b, c, seed=seed)
            model = fit.FitModel(m, r, b, c)
            x = model.pack(u, w)
            f1, g1 = model.fg(x)
            f2, g2 = model.fg_full(x)
            self.assertAlmostEqual(f1, f2, delta=1e-9 * max(1.0, abs(f2)))
            np.testing.assert_allclose(g1, g2, rtol=1e-9, atol=1e-9)

    def test_packed_gradient_matches_finite_differences(self):
        m, u, w = _setup(seed=3)
        model = fit.FitModel(m, 3, 4, 2)
        x = model.pack(u, w)
        _, g = model.fg(x)
        for idx in np.random.default_rng(4).choice(x.size, 12, replace=False):
            h = 1e-6
            xp, xm = x.copy(), x.copy()
            xp[idx] += h
            xm[idx] -= h
            num = (model.fg(xp)[0] - model.fg(xm)[0]) / (2 * h)
            self.assertAlmostEqual(g[idx], num, delta=1e-5 * max(1.0, abs(num)))

    def test_weight_only_refit_decreases_loss_and_keeps_vectors(self):
        m, u, w = _setup(seed=5)
        before = fit.FitModel(m, 3, 4, 2).loss(u, w)
        w2, e = fit.refit_weights(m, u, w, 40, verbose=False)
        after = fit.FitModel(m, 3, 4, 2).loss(u, w2)
        self.assertLess(after, before)
        self.assertAlmostEqual(after, (e / 1e3) ** 2, places=8)
        self.assertEqual(w2.shape, w.shape)
        # deterministic: the same inputs give bitwise equal weights
        w3, _ = fit.refit_weights(m, u, w, 40, verbose=False)
        self.assertTrue(np.array_equal(w2, w3))

    def test_c_truncate_table_refuses_bad_c(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                fit.c_truncate_table("/nonexistent", 10, bad)


if __name__ == "__main__":
    unittest.main()
