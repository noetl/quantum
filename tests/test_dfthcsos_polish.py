"""Data-free tests of the post-quantization grid polish (vqcc.dfthcsos_polish)."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_polish as pol
from vqcc import dfthcsos_words as wm


def _problem(n=5, r=2, b=3, c=2, brot=6, seed=7):
    rng = np.random.default_rng(seed)
    # target: a random sum of symmetric (x) symmetric terms, so M is pair-symmetric
    m = np.zeros((n * n, n * n))
    for _ in range(4):
        a = rng.standard_normal((n, n))
        a = a + a.T
        m += np.outer(a.ravel(), a.ravel())
    m /= np.sqrt(np.sum(m * m))
    tree = wm.star_tree(n)
    words = rng.integers(0, 1 << brot, size=(r, b, n - 1))
    w = 0.3 * rng.standard_normal((r, b, c))
    model = cm.FitModel(m, r, b, c)
    gn = cm.GNModel(cm.packed_target(model), model.M2, r, b, c)
    return m, model, gn, tree, words, w, brot


class PolishTest(unittest.TestCase):
    def test_state_loss_matches_fit_model(self):
        m, model, gn, tree, words, w, brot = _problem()
        st = pol.GridState(gn, words, tree, brot, w)
        self.assertAlmostEqual(st.err2, model.err_mha(st.uh, w), places=8)

    def test_move_deltas_exact(self):
        m, model, gn, tree, words, w, brot = _problem()
        st = pol.GridState(gn, words, tree, brot, w)
        for r, b in ((0, 0), (1, 2)):
            cw, meta = pol.candidate_words(st.words[r, b], brot, radius=2)
            self.assertEqual(cw.shape, (4 * (st.N - 1), st.N - 1))
            self.assertTrue(np.all(np.abs(cw - st.words[r, b]).sum(axis=1) > 0))
            cv = st.decode(cw)
            df = pol.move_deltas(st, r, b, cv)
            for i in (0, 3, len(cw) - 1):
                w2 = st.words.copy()
                w2[r, b] = cw[i]
                ref = pol.GridState(gn, w2, tree, brot, w).f - st.f
                self.assertAlmostEqual(df[i], ref, delta=1e-10 * max(1.0, abs(st.f)))

    def test_apply_move_keeps_caches_exact(self):
        m, model, gn, tree, words, w, brot = _problem()
        st = pol.GridState(gn, words, tree, brot, w)
        cw, _ = pol.candidate_words(st.words[1, 1], brot)
        cv = st.decode(cw)
        df = pol.move_deltas(st, 1, 1, cv)
        i = int(np.argmin(df))
        pol.apply_move(st, 1, 1, cw[i], cv[i], float(df[i]))
        fresh = pol.GridState(gn, st.words, tree, brot, w)
        np.testing.assert_allclose(st.xp, fresh.xp, atol=1e-12)
        np.testing.assert_allclose(st.g, fresh.g, atol=1e-12)
        np.testing.assert_allclose(st.y, fresh.y, atol=1e-12)
        self.assertAlmostEqual(st.f, fresh.f, delta=1e-10)

    def test_sweep_monotone_and_words_in_range(self):
        m, model, gn, tree, words, w, brot = _problem()
        st = pol.GridState(gn, words, tree, brot, w)
        f0 = st.f
        info = pol.descent_sweep(st, radius=1)
        self.assertLessEqual(st.f, f0)
        self.assertGreater(info["moves"], 0)
        self.assertLess(abs(info["drift"]), 1e-9)
        self.assertTrue(np.all((st.words >= 0) & (st.words < (1 << brot))))
        np.testing.assert_allclose(
            st.uh, st.decode(st.words.reshape(-1, st.N - 1)).reshape(st.uh.shape), atol=1e-14)

    def test_hard_grid_descent_deterministic_and_improves(self):
        m, model, gn, tree, words, w, brot = _problem()
        quiet = lambda *_: None  # noqa: E731
        a = pol.hard_grid_descent(m, words, w, tree, brot, rounds=3, refit_steps=5, log=quiet)
        b = pol.hard_grid_descent(m, words, w, tree, brot, rounds=3, refit_steps=5, log=quiet)
        np.testing.assert_array_equal(a["words"], b["words"])
        np.testing.assert_array_equal(a["w"], b["w"])
        self.assertLess(a["err2"], model.err_mha(pol.GridState(gn, words, tree, brot, w).uh, w))
        errs = [h[1] for h in a["history"]]
        self.assertTrue(all(e1 <= e0 + 1e-12 for e0, e1 in zip(errs, errs[1:])))


if __name__ == "__main__":
    unittest.main()
