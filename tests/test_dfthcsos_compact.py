"""Data-free tests of vqcc/dfthcsos_compact.py on tiny synthetic factorizations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_words as words_mod
from vqcc.dfthcsos_fit import FitModel


def _model_m(u, w):
    """Exact ``M = sum_rc X_rc (x) X_rc`` (N^2 x N^2) of a factorization."""

    uh = cm.unit_rows(u)
    r, b, n = uh.shape
    xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, w).reshape(-1, n * n)
    return xs.T @ xs


def _random(r=2, b=4, c=2, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((r, b, n)), rng.standard_normal((r, b, c))


class PackedTests(unittest.TestCase):
    def test_packed_atoms_inner_product(self):
        u, _ = _random()
        uh = cm.unit_rows(u.reshape(-1, 6))
        k = cm.packed_atoms(uh)
        np.testing.assert_allclose(k @ k.T, (uh @ uh.T) ** 2, atol=1e-12)

    def test_packed_x_matches_fit_model_loss(self):
        u, w = _random(seed=1)
        m = _model_m(*_random(r=1, b=3, c=2, seed=2))  # pair-symmetric like the real target
        model = FitModel(m, 2, 4, 2)
        xp = cm.packed_x(u, w)
        mp = cm.packed_target(model)
        self.assertAlmostEqual(model.loss(u, w), float(np.sum((xp.T @ xp - mp) ** 2)), places=8)

    def test_unpack_sym_roundtrip(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal((5, 5))
        a = a + a.T
        iu, scale = cm._packing(5)
        np.testing.assert_allclose(cm.unpack_sym(a[iu] * scale, 5), a, atol=1e-12)

    def test_rank_bound_zero_at_true_rank(self):
        u, w = _random(r=2, b=3, c=2, seed=4)
        m = _model_m(u, w)
        mp = cm.packed_target(FitModel(m, 2, 3, 2))
        self.assertLess(cm.rank_bound(mp, 4)["err2_floor_mHa"], 1e-6)
        self.assertGreater(cm.rank_bound(mp, 2)["err2_floor_mHa"], 1e-3)


class CoreSolveTests(unittest.TestCase):
    def test_core_solve_recovers_exact_weights(self):
        u, w = _random(r=2, b=4, c=2, n=6, seed=5)
        m = _model_m(u, w)
        model = FitModel(m, 2, 4, 2)
        out = cm.solve_core(cm.packed_target(model), u, 2, m2=model.M2, iters=2000, tol=1e-14)
        self.assertLess(model.loss(u, out["w"]), 1e-12 * model.M2)
        self.assertLess(abs(out["loss_core"]), 1e-10 * model.M2)

    def test_core_solve_large_operator_form_agrees(self):
        u, w = _random(r=3, b=3, c=2, n=6, seed=6)
        m = _model_m(u, w)
        model = FitModel(m, 3, 3, 2)
        mp = cm.packed_target(model)
        dense = cm.solve_core(mp, u, 2, iters=500, tol=1e-14)
        blocked = cm.solve_core(mp, u, 2, iters=500, tol=1e-14, dense_max=0)
        np.testing.assert_allclose(blocked["Z"], dense["Z"], atol=1e-8 * np.abs(dense["Z"]).max())
        uh = cm.unit_rows(u).reshape(-1, 6)
        s = (uh @ uh.T) ** 2
        k = cm.packed_atoms(uh)
        h = k @ mp @ k.T
        for g in range(3):
            blk = slice(3 * g, 3 * g + 3)
            lhs = sum(s[blk, 3 * t:3 * t + 3] @ dense["Z"][t] @ s[3 * t:3 * t + 3, blk]
                      for t in range(3))
            np.testing.assert_allclose(lhs, h[blk, blk], atol=1e-7 * np.abs(h).max())


class InitTests(unittest.TestCase):
    def test_somp_finds_generating_atoms(self):
        rng = np.random.default_rng(7)
        pool = cm.unit_rows(rng.standard_normal((12, 6)))
        coef = rng.standard_normal((3, 2))
        y = coef.T @ cm.packed_atoms(pool[[2, 5, 9]])
        sel, got = cm.somp_atoms(y, pool, 3)
        self.assertEqual(sorted(sel), [2, 5, 9])
        np.testing.assert_allclose(got.T @ cm.packed_atoms(pool[sel]), y, atol=1e-10)

    def test_merge_of_shared_atom_groups_is_exact(self):
        rng = np.random.default_rng(8)
        ua = rng.standard_normal((3, 6))
        ub = rng.standard_normal((3, 6))
        u = np.stack([ua, ua, ub, ub])  # groups 0,1 and 2,3 share their atoms
        w = rng.standard_normal((4, 3, 1))
        m = _model_m(u, w)
        out = cm.merge_init(u, w, 2, 3, 2)
        self.assertEqual(out["clusters"], [[0, 1], [2, 3]])
        model = FitModel(m, 2, 3, 2)
        self.assertLess(model.loss(out["U"], out["w"]), 1e-16 * model.M2 + 1e-18)

    def test_merge_pads_short_pools(self):
        u, w = _random(r=4, b=2, c=1, n=6, seed=9)
        out = cm.merge_init(u, w, 2, 7, 2)
        self.assertEqual(out["U"].shape, (2, 7, 6))
        self.assertTrue(np.all(np.isfinite(out["U"])) and np.all(np.isfinite(out["w"])))
        np.testing.assert_allclose(np.linalg.norm(out["U"], axis=2), 1.0, atol=1e-12)

    def test_df_init_shapes_and_quality(self):
        u, w = _random(r=2, b=4, c=2, n=6, seed=10)
        m = _model_m(u, w)
        model = FitModel(m, 2, 4, 2)
        out = cm.df_init(cm.packed_target(model), 2, 4, 2)
        self.assertEqual(out["U"].shape, (2, 4, 6))
        self.assertLess(model.loss(out["U"], out["w"]), model.M2)

    def test_offsets_from_is_exact_on_same_span(self):
        u, w = _random(seed=11)
        woff = np.random.default_rng(12).standard_normal((2, 2))
        got = cm.offsets_from(u, w, woff, u, w)
        np.testing.assert_allclose(got, woff, atol=1e-6)

    def test_cluster_groups_respects_max_size(self):
        u, w = _random(r=6, b=2, c=1, n=5, seed=13)
        xp = cm.packed_x(u, w).reshape(6, 1, -1)
        cl = cm.cluster_groups(list(xp), 3, 1, max_size=2)
        self.assertEqual(sorted(i for c in cl for i in c), list(range(6)))
        self.assertTrue(all(len(c) == 2 for c in cl))


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        ut, wt = _random(r=2, b=4, c=2, n=6, seed=14)
        self.m = _model_m(ut, wt)
        self.u, self.w = cm.perturb(ut, wt, 0.3, seed=15)

    def test_lbfgs_decreases_and_checkpoints_resume_deterministically(self):
        model = FitModel(self.m, 2, 4, 2)
        e0 = model.err_mha(self.u, self.w)
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "s.npz"
            u1, w1, e1, h1 = cm.lbfgs_fit(self.m, self.u, self.w, 40, chunk=20, ckpt=ck,
                                          log=lambda *_: None)
            self.assertLess(e1, e0)
            st = np.load(ck)
            self.assertAlmostEqual(float(st["err2"]), e1, places=9)
            u2, w2, e2, _ = cm.lbfgs_fit(self.m, self.u, self.w, 40, chunk=20,
                                         log=lambda *_: None)
            np.testing.assert_array_equal(u1, u2)
            u3, w3, e3, h3 = cm.lbfgs_fit(self.m, st["U"], st["w"], 20, chunk=20,
                                          history=st["history"], log=lambda *_: None)
            self.assertLessEqual(e3, e1 + 1e-12)
            self.assertGreater(h3[-1][0], h1[-1][0])

    def test_adam_decreases(self):
        model = FitModel(self.m, 2, 4, 2)
        e0 = model.err_mha(self.u, self.w)
        with tempfile.TemporaryDirectory() as d:
            u1, w1, e1, h = cm.adam_fit(self.m, self.u, self.w, 60, lr=1e-2, every=30,
                                        ckpt=Path(d) / "a.npz", log=lambda *_: None)
            self.assertLess(e1, e0)
            self.assertIn("adam_t", np.load(Path(d) / "a.npz").files)

    def test_mask_pins_components(self):
        mask = np.ones((2, 4, 6), bool)
        mask[:, :, 3] = False
        u, w, _, _ = cm.lbfgs_fit(self.m, self.u, self.w, 10, chunk=10, mask=mask,
                                  log=lambda *_: None)
        self.assertTrue(np.all(u[:, :, 3] == 0.0))


class GaussNewtonTests(unittest.TestCase):
    def setUp(self):
        ut, wt = _random(r=2, b=4, c=2, n=6, seed=20)
        self.m = _model_m(ut, wt)
        self.model = FitModel(self.m, 2, 4, 2)
        self.gn = cm.GNModel(cm.packed_target(self.model), self.model.M2, 2, 4, 2)
        u, w = cm.perturb(ut, wt, 0.3, seed=21)
        self.uh, self.w = cm.unit_rows(u), w

    def test_loss_and_gradient_match_fit_model(self):
        f, _, gx = self.gn.loss_grad(self.uh, self.w)
        f0, g0 = self.model.fg(self.model.pack(self.uh, self.w))
        self.assertAlmostEqual(f, f0, places=9)
        gu, gw = self.gn.vjp(self.uh, self.w, self.gn.atoms(self.uh), gx)
        g0u, g0w = self.model.unpack(g0)
        np.testing.assert_allclose(gw, g0w, atol=1e-9)
        np.testing.assert_allclose(gu, g0u, atol=1e-9)  # unit rows: tangent gradients agree

    def test_jvp_vjp_adjoint(self):
        rng = np.random.default_rng(22)
        du = rng.standard_normal(self.uh.shape)
        du -= self.uh * np.sum(self.uh * du, axis=2, keepdims=True)
        dw = rng.standard_normal(self.w.shape)
        k = self.gn.atoms(self.uh)
        dx = self.gn.jvp(self.uh, self.w, k, du, dw)
        gx = rng.standard_normal(dx.shape)
        gu, gw = self.gn.vjp(self.uh, self.w, k, gx)
        self.assertAlmostEqual(float(np.sum(dx * gx)), float(np.sum(gu * du) + np.sum(gw * dw)),
                               places=9)

    def test_lm_lambda_penalty_lowers_weight_norm(self):
        kw = dict(every=10, log=lambda *_: None)
        _, w0, _, _ = cm.lm_fit(self.m, self.uh, self.w, 20, **kw)
        _, w1, _, _ = cm.lm_fit(self.m, self.uh, self.w, 20, lambda_penalty=1e-1 * self.model.M2
                                / max(float(np.sum(np.abs(self.w).sum(1) ** 2)), 1e-30), **kw)
        lam = lambda w: float(np.sum(np.abs(w).sum(1) ** 2))
        self.assertLess(lam(w1), lam(w0))

    def test_lm_quantize_puts_rows_on_grid_and_refits(self):
        tree = words_mod.star_tree(6)
        gv, gw, words, e, rows = cm.lm_quantize(self.m, self.uh, self.w, tree, 6, stages=3,
                                                steps=5, log=lambda *_: None, polish_rounds=2,
                                                polish_frac=0.25)
        np.testing.assert_allclose(
            words_mod.words_to_vectors(words.reshape(-1, 5), tree, 6).reshape(gv.shape), gv,
            atol=1e-12)
        self.assertEqual(rows[2][1], 8)
        self.assertLessEqual(rows[-1][3], rows[2][3] + 1e-9)
        self.assertAlmostEqual(e, self.model.err_mha(gv, gw), places=9)
        self.assertLess(rows[0][3], rows[0][2] - 1e-9)  # the refit must help

    def test_aware_grid_not_worse_than_nearest(self):
        tree = words_mod.star_tree(6)
        v0, _ = cm.grid_vectors(self.uh, tree, 5)
        v1, w1 = cm.grid_vectors(self.uh, tree, 5, aware=1)
        uh = cm.sign_gauge_root(self.uh)
        loss = lambda v: np.sum(1 - np.sum(v * uh, axis=2) ** 2)
        self.assertLessEqual(loss(v1), loss(v0) + 1e-12)
        np.testing.assert_allclose(words_mod.words_to_vectors(w1.reshape(-1, 5), tree, 5)
                                   .reshape(v1.shape), v1, atol=1e-12)

    def test_lm_decreases_fast(self):
        e0 = self.model.err_mha(self.uh, self.w)
        u, w, e, hist = cm.lm_fit(self.m, self.uh, self.w, 30, every=10, log=lambda *_: None)
        self.assertLess(e, 0.1 * e0)
        self.assertEqual(len(hist), 3)


class CostAndSparsityTests(unittest.TestCase):
    def test_predict_shape_uses_heuristic_and_cap(self):
        heur = {"T": 6000, "persistent": 62, "temporary": 303}
        rows = cm.predict_shape(heur, 10, 129, 8)
        best = rows[0]
        self.assertLessEqual(best["qubits"], 128)
        self.assertEqual(best["Q"], 62 + best["J"] * 8 + 303)
        self.assertAlmostEqual(best["ratio"], cm.REFERENCE_SCORE / (49.05 * best["T"] * best["Q"]))
        sparse = cm.predict_shape(heur, 10, 129, 8,
                                  loader_per_circuit=lambda j, a: [100.0] * -(-75 // j))
        self.assertGreater(sparse[0]["ratio"], best["ratio"])

    def test_star_tree_zero_component_gives_zero_word(self):
        rng = np.random.default_rng(16)
        v = rng.standard_normal((5, 6))
        v[:, [2, 4]] = 0.0
        v[0, 0] = -abs(v[0, 0])
        v = cm.sign_gauge_root(v)
        tree = words_mod.star_tree(6)
        words = words_mod.angles_to_words(words_mod.vectors_to_angles(v, tree), 8)
        self.assertTrue(np.all(words[:, 1] == 0) and np.all(words[:, 3] == 0))

    def test_sparsity_report_matches_model_family(self):
        from vqcc import dfthcsos_qrom as qrom

        rng = np.random.default_rng(17)
        words = rng.integers(0, 256, (40, 12)) * (rng.random((40, 12)) < 0.2)
        rep = cm.sparsity_report(words, 8, 4, max_anc=None)
        fam = qrom.model_family(words, 4, 8)
        self.assertAlmostEqual(rep["toffoli_one_pass"], fam["toffoli_one_pass"])
        act = cm.file_activity(words, 4)
        self.assertEqual(rep["sum_m"], int(act.sum()))

    def test_order_rows_is_legal(self):
        rng = np.random.default_rng(18)
        n_one, r, b = 4, 3, 5
        words = rng.integers(0, 256, (n_one + r * b, 8)) * (rng.random((n_one + r * b, 8)) < 0.3)
        perm, gperm, within = cm.order_rows(words, n_one, r, b, 2)
        self.assertEqual(sorted(perm.tolist()), list(range(n_one + r * b)))
        self.assertEqual(sorted(perm[:n_one].tolist()), list(range(n_one)))
        for g_new, g_old in enumerate(gperm):
            blk = perm[n_one + g_new * b:n_one + (g_new + 1) * b]
            np.testing.assert_array_equal(blk, n_one + g_old * b + within[g_new])

    def test_prune_mask_entries_and_chunks(self):
        u, w = _random(r=2, b=3, c=2, n=7, seed=23)
        m1 = cm.prune_mask(u, w, None, 0.5)
        self.assertTrue(np.all(m1[..., 0]))
        self.assertTrue(np.all(m1.sum(2) >= 1))
        pruned = int((~m1).sum())
        self.assertTrue(0 < pruned <= 0.5 * 2 * 3 * 7)
        chunks = cm.chunks_for_star(list(range(7)), 2)  # orbitals 1,2 -> 0; 3,4 -> 1; 5,6 -> 2
        np.testing.assert_array_equal(chunks, [0, 0, 0, 1, 1, 2, 2])
        m2 = cm.prune_mask(u, w, None, 0.5, chunks=chunks)
        for g in range(2):
            for b in range(3):
                for cols in ([3, 4], [5, 6]):
                    self.assertIn(int(m2[g, b, cols].sum()), (0, 2))
        self.assertTrue(np.all(m2[..., 0]))

    def test_star_order_is_permutation_rooted_at_zero(self):
        rng = np.random.default_rng(19)
        u = rng.standard_normal((20, 7)) * (rng.random((20, 7)) < 0.4)
        order = cm.star_order_by_cosupport(u)
        self.assertEqual(order[0], 0)
        self.assertEqual(sorted(order), list(range(7)))
        words_mod.star_tree(7, order)  # valid tree


if __name__ == "__main__":
    unittest.main()
