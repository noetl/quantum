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
    def test_save_state_without_history(self):  # merge init with no optimizer steps
        with tempfile.TemporaryDirectory() as d:
            cm.save_state(Path(d) / "s.npz", np.ones((1, 2, 3)), np.ones((1, 2, 1)),
                          np.zeros((1, 1)), 1.0, None)
            with np.load(Path(d) / "s.npz") as z:
                self.assertEqual(z["history"].shape, (0, 3))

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

    def test_adam_interrupted_resume_equals_uninterrupted(self):
        class Stop(Exception):
            pass

        def killer(at):
            def log(msg):
                if f"adam step {at} " in msg:  # dies before that step's checkpoint is written
                    raise Stop
            return log

        with tempfile.TemporaryDirectory() as d:
            u1, w1, e1, h1 = cm.adam_fit(self.m, self.u, self.w, 60, lr=1e-2, every=10,
                                         ckpt=Path(d) / "full.npz", log=lambda *_: None)
            ck = Path(d) / "cut.npz"
            with self.assertRaises(Stop):
                cm.adam_fit(self.m, self.u, self.w, 60, lr=1e-2, every=10, ckpt=ck,
                            log=killer(40))
            st = cm._load_npz(ck)
            self.assertEqual(int(st["adam_t"]), 30)
            self.assertEqual(int(st["adam_total"]), 60)
            self.assertLessEqual(float(st["best_err2"]), float(st["err2"]) + 1e-12)
            # resumed like the CLI: same --adam-steps, U/w of the file (the current iterate)
            u2, w2, e2, h2 = cm.adam_fit(self.m, st["U"], st["w"], 60, lr=1e-2, every=10,
                                         ckpt=ck, history=st["history"], state=st,
                                         log=lambda *_: None)
            np.testing.assert_array_equal(u1, u2)
            np.testing.assert_array_equal(w1, w2)
            self.assertEqual(e1, e2)
            self.assertEqual([h[:2] for h in h1], [h[:2] for h in h2])
            full, cut = cm._load_npz(Path(d) / "full.npz"), cm._load_npz(ck)
            for k in ("U", "w", "adam_m1", "adam_m2", "adam_x", "adam_best_x", "best_U"):
                np.testing.assert_array_equal(full[k], cut[k], err_msg=k)
            self.assertEqual(int(cut["adam_t"]), 60)

    def test_adam_legacy_state_tuple_still_works(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "a.npz"
            cm.adam_fit(self.m, self.u, self.w, 20, lr=1e-2, every=10, ckpt=ck,
                        log=lambda *_: None)
            st = cm._load_npz(ck)
            u, w, e, _ = cm.adam_fit(self.m, st["U"], st["w"], 10, lr=1e-2, every=10,
                                     state=(st["adam_m1"], st["adam_m2"], int(st["adam_t"])),
                                     log=lambda *_: None)
            self.assertTrue(np.isfinite(e))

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

    def test_lm_interrupted_resume_equals_uninterrupted(self):
        quiet = lambda *_: None  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            full = {}
            u1, w1, e1, h1 = cm.lm_fit(self.m, self.uh, self.w, 12, every=2, log=quiet,
                                       ckpt=Path(d) / "full.npz", state_out=full)
            ck = Path(d) / "cut.npz"
            cm.lm_fit(self.m, self.uh, self.w, 5, every=2, log=quiet, ckpt=ck)  # "killed" at 5
            st = cm._load_npz(ck)
            self.assertEqual(int(st["lm_step"]), 5)
            self.assertIn("lm_lam", st)
            u2, w2, e2, h2 = cm.lm_fit(self.m, st["U"], st["w"], 7, every=2, log=quiet,
                                       ckpt=ck, history=st["history"], state=st)
            np.testing.assert_array_equal(u1, u2)
            np.testing.assert_array_equal(w1, w2)
            self.assertEqual(e1, e2)
            cut = cm._load_npz(ck)
            self.assertEqual(int(cut["lm_step"]), 12)
            self.assertEqual(float(cut["lm_lam"]), full["lm_lam"])
            # resuming with the damping reset (the old behaviour) is a different run
            u3, _, _, _ = cm.lm_fit(self.m, st["U"], st["w"], 7, every=2, log=quiet)
            self.assertFalse(np.array_equal(u1, u3))

    def test_cli_lm_replay_legacy_state_and_split_resume(self):
        """``--init resume --lm-steps N --keep-woff`` (the m16 replay) on a pre-fix state file,
        and 3 + 3 CLI steps equal 6."""

        from unittest import mock

        from vqcc import dfthcsos_fit

        woff = np.full((2, 2), 0.25)
        legacy = dict(U=self.uh, w=self.w, Woff=woff, err2=1.0, history=np.zeros((0, 3)))

        def run(out, steps):
            with mock.patch.object(dfthcsos_fit, "load_target",
                                   return_value=(None, None, self.m)), \
                    mock.patch("builtins.print"):
                rc = cm.main(["--data-dir", "unused", "--shape", "2,4,2", "--init", "resume",
                              "--out", str(out), "--lm-steps", str(steps), "--lm-cg", "40",
                              "--lbfgs-iters", "0", "--keep-woff"])
            self.assertEqual(rc, 0)
            return cm._load_npz(out / "state.npz")

        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            for o in (a, b):
                o.mkdir()
                np.savez(o / "state.npz", **legacy)
            s6 = run(a, 6)
            ref = cm.lm_fit(self.m, self.uh, self.w, 6, cg_iters=40, log=lambda *_: None)
            np.testing.assert_array_equal(s6["U"], ref[0])
            np.testing.assert_array_equal(s6["w"], ref[1])
            np.testing.assert_array_equal(s6["Woff"], woff)
            self.assertEqual(int(s6["lm_step"]), 6)
            run(b, 3)
            s33 = run(b, 3)
            np.testing.assert_array_equal(s33["U"], s6["U"])
            np.testing.assert_array_equal(s33["w"], s6["w"])
            self.assertEqual(float(s33["lm_lam"]), float(s6["lm_lam"]))
            self.assertEqual(int(s33["lm_step"]), 6)

    def test_lm_resume_validates_objective_and_config(self):
        quiet = lambda *_: None  # noqa: E731
        st = {}
        fz = np.zeros((2, 4), bool)
        fz[0, 1] = True
        cm.lm_fit(self.m, self.uh, self.w, 3, log=quiet, state_out=st, lambda_penalty=1e-3,
                  frozen=fz)
        self.assertEqual(int(st["lm_version"]), cm.LM_STATE_VERSION)
        self.assertEqual(float(st["lm_lambda_penalty"]), 1e-3)
        np.testing.assert_array_equal(st["lm_frozen"], fz)
        ok = cm.lm_fit(self.m, self.uh, self.w, 2, log=quiet, state=st, lambda_penalty=1e-3,
                       frozen=fz)
        self.assertTrue(np.isfinite(ok[2]))
        for kw, word in ((dict(lambda_penalty=0.0, frozen=fz), "lambda_penalty"),
                         (dict(lambda_penalty=1e-3, frozen=fz, penalty_eps=1e-6), "penalty_eps"),
                         (dict(lambda_penalty=1e-3), "frozen"),
                         (dict(lambda_penalty=1e-3, frozen=fz, cg_iters=7), "cg_iters"),
                         (dict(lambda_penalty=1e-3, frozen=fz, mask=np.ones((2, 4, 6))
                               - np.eye(6)[3]), "mask")):
            with self.assertRaisesRegex(ValueError, word):
                cm.lm_fit(self.m, self.uh, self.w, 2, log=quiet, state=st, **kw)
        legacy = {k: v for k, v in st.items() if k in ("lm_lam", "lm_step", "lm_U", "lm_w")}
        with self.assertRaisesRegex(ValueError, "lm_version"):
            cm.lm_fit(self.m, self.uh, self.w, 2, log=quiet, state=legacy, lambda_penalty=1e-3,
                      frozen=fz)

    def test_lm_interrupted_resume_with_penalty_and_frozen_rows(self):
        quiet = lambda *_: None  # noqa: E731
        fz = np.zeros((2, 4), bool)
        fz[1, [0, 3]] = True
        kw = dict(every=2, log=quiet, lambda_penalty=5e-3, frozen=fz, cg_iters=30)
        with tempfile.TemporaryDirectory() as d:
            u1, w1, e1, _ = cm.lm_fit(self.m, self.uh, self.w, 10, ckpt=Path(d) / "f.npz", **kw)
            ck = Path(d) / "cut.npz"
            cm.lm_fit(self.m, self.uh, self.w, 4, ckpt=ck, **kw)  # "killed" after step 4
            st = cm._load_npz(ck)
            self.assertEqual(int(st["lm_step"]), 4)
            u2, w2, e2, _ = cm.lm_fit(self.m, st["U"], st["w"], 6, ckpt=ck,
                                      history=st["history"], state=st, **kw)
            np.testing.assert_array_equal(u1, u2)
            np.testing.assert_array_equal(w1, w2)
            self.assertEqual(e1, e2)
            np.testing.assert_array_equal(u1[fz], cm.normalize_state(self.uh, self.w)[0][fz])

    def test_cli_resume_refuses_new_penalty_without_lm_restart(self):
        from unittest import mock

        from vqcc import dfthcsos_fit

        def run(out, steps, *extra):
            with mock.patch.object(dfthcsos_fit, "load_target",
                                   return_value=(None, None, self.m)), \
                    mock.patch("builtins.print"):
                return cm.main(["--data-dir", "unused", "--shape", "2,4,2", "--init", "resume",
                                "--out", str(out), "--lm-steps", str(steps), "--lm-cg", "40",
                                "--lbfgs-iters", "0", "--keep-woff", *extra])

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            np.savez(out / "state.npz", U=self.uh, w=self.w, Woff=np.zeros((2, 2)), err2=1.0,
                     history=np.zeros((0, 3)))
            self.assertEqual(run(out, 3), 0)
            # refused before the target is loaded (SystemExit, as the GPU CLI)
            with self.assertRaisesRegex(SystemExit, "lambda_penalty"):
                run(out, 3, "--lambda-penalty", "1e-3")
            self.assertEqual(run(out, 3, "--lambda-penalty", "1e-3", "--lm-restart"), 0)
            s = cm._load_npz(out / "state.npz")
            self.assertEqual(float(s["lm_lambda_penalty"]), 1e-3)
            self.assertEqual(int(s["lm_step"]), 3)  # a new LM run (its own step counter)
            self.assertEqual(run(out, 2, "--lambda-penalty", "1e-3"), 0)  # same objective: OK
            self.assertEqual(int(cm._load_npz(out / "state.npz")["lm_step"]), 5)

    def _zero_star_problem(self):
        tree = words_mod.star_tree(6, [0, 4, 1, 5, 2, 3])  # a non-default child order
        uh = cm.sign_gauge_root(self.uh.copy())
        uh[0, :2, 2] = 0.0
        uh[1, 1, [3, 5]] = 0.0
        uh[1, 3, 4] = 0.0
        return tree, cm.unit_rows(uh)

    def test_intended_zero_masks_on_star_and_path_trees(self):
        tree, uh = self._zero_star_problem()
        zw = cm.intended_zero_words(uh, tree)
        self.assertEqual(int(zw.sum()), 5)
        mask = cm.zero_word_component_mask(zw, tree)
        np.testing.assert_array_equal(~mask, uh == 0.0)
        path = words_mod.path_tree(6)  # edges (0,1),(1,2),...: angle k zero <=> u[k+1:] == 0
        v = np.zeros((1, 1, 6))
        v[0, 0, :3] = [0.6, 0.0, 0.8]
        zp = cm.intended_zero_words(v, path)
        np.testing.assert_array_equal(zp[0, 0], [False, False, True, True, True])
        np.testing.assert_array_equal(cm.zero_word_component_mask(zp, path)[0, 0],
                                      [True, True, True, False, False, False])

    def test_lm_quantize_keeps_intended_zero_words_on_star_tree(self):
        tree, uh = self._zero_star_problem()
        zw = cm.intended_zero_words(uh, tree)
        gv, gw, words, e, _ = cm.lm_quantize(self.m, uh, self.w, tree, 6, stages=3, steps=6,
                                             log=lambda *_: None, polish_rounds=3,
                                             polish_frac=0.25, polish_steps=5, aware=1)
        self.assertTrue(np.all(words[zw] == 0))
        self.assertTrue(np.all(gv[uh == 0.0] == 0.0))
        np.testing.assert_allclose(
            words_mod.words_to_vectors(words.reshape(-1, 5), tree, 6).reshape(gv.shape), gv,
            atol=1e-12)
        self.assertAlmostEqual(e, self.model.err_mha(gv, gw), places=9)
        # the official-tree contract (gauge False) does not pin anything by default
        _, _, w2, _, _ = cm.lm_quantize(self.m, uh, self.w, tree, 6, stages=3, steps=6,
                                        log=lambda *_: None, gauge=False)
        self.assertEqual(w2.shape, words.shape)

    def test_lm_quantize_interrupted_resume_equals_uninterrupted(self):
        class Stop(Exception):
            pass

        tree, uh = self._zero_star_problem()
        kw = dict(stages=4, steps=4, polish_rounds=3, polish_frac=0.25, polish_steps=4,
                  lambda_penalty=1e-3, aware=1)

        def killer(word):
            def log(msg):
                if word in msg:
                    raise Stop
            return log

        with tempfile.TemporaryDirectory() as d:
            full = cm.lm_quantize(self.m, uh, self.w, tree, 6, log=lambda *_: None,
                                  ckpt=Path(d) / "full.npz", **kw)
            for word, cursor in (("stage 2", (2, 0)), ("polish b6 round 2", (4, 2))):
                ck = Path(d) / f"cut{cursor[0]}{cursor[1]}.npz"
                with self.assertRaises(Stop):
                    cm.lm_quantize(self.m, uh, self.w, tree, 6, log=killer(word), ckpt=ck, **kw)
                st = cm._load_npz(ck)
                self.assertEqual((int(st["lmq_stage"]), int(st["lmq_polish"])), cursor)
                res = cm.lm_quantize(self.m, uh, self.w, tree, 6, log=lambda *_: None, ckpt=ck,
                                     state=st, **kw)
                for a, b in zip(full[:4], res[:4]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(full[4], res[4])
                np.testing.assert_array_equal(cm._load_npz(ck)["lmq_store_w"],
                                              cm._load_npz(Path(d) / "full.npz")["lmq_store_w"])
            with self.assertRaisesRegex(ValueError, "lambda_penalty"):
                cm.lm_quantize(self.m, uh, self.w, tree, 6, log=lambda *_: None, state=st,
                               **dict(kw, lambda_penalty=0.0))
            with self.assertRaisesRegex(ValueError, "source_sha256"):
                cm.lm_quantize(self.m, uh, 1.01 * self.w, tree, 6, log=lambda *_: None,
                               state=st, **kw)

    def test_lm_state_without_new_keys_starts_fresh(self):  # pre-fix state files
        quiet = lambda *_: None  # noqa: E731
        legacy = {"U": self.uh, "w": self.w, "Woff": np.zeros((2, 2)), "err2": 1.0,
                  "history": np.zeros((0, 3))}
        a = cm.lm_fit(self.m, self.uh, self.w, 6, every=3, log=quiet, state=legacy)
        b = cm.lm_fit(self.m, self.uh, self.w, 6, every=3, log=quiet)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[2], b[2])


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
