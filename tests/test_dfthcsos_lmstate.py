"""Data-free tests of vqcc/dfthcsos_lmstate.py: the versioned LM checkpoint schema shared by the
CPU ``lm_fit`` and the GPU ``lm_fit_gpu`` / ``scripts/dfthcsos_gpu_fit.py``.

No torch needed: the GPU-style checkpoint is written through the same helpers ``lm_fit_gpu``
uses (``lm_config`` + ``lm_resume_keys`` + the ``mask`` key, saved with
``vqcc.dfthcsos_gpu.save_state``, which is numpy-only), and the GPU CLI's resume selection is
exercised before it imports torch.  The torch-side round trips are in
``tests/test_dfthcsos_gpu.py`` (skipped without torch).
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_gpu as gpu
from vqcc import dfthcsos_lmstate as lms

ROOT = Path(__file__).resolve().parents[1]
R, B, C, N = 2, 4, 2, 6
QUIET = {"log": lambda *_: None}


def _problem(seed=30):
    rng = np.random.default_rng(seed)
    ut, wt = rng.standard_normal((R, B, N)), rng.standard_normal((R, B, C))
    uh = cm.unit_rows(ut)
    xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, wt).reshape(-1, N * N)
    m = xs.T @ xs
    u, w = cm.perturb(ut, wt, 0.3, seed=seed + 1)
    return m, cm.unit_rows(u), w


def _mask():
    mk = np.ones((R, B, N), bool)
    mk[0, 1, 4:] = False
    mk[1, 3, 0] = False
    return mk


def _frozen():
    fz = np.zeros((R, B), bool)
    fz[1, 2] = True
    return fz


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _gpu_style_ckpt(path, u, w, *, lam=0.0123, step=7, mu=1e-3, eps=1e-8, cg=30, frozen=None,
                    mask=None, legacy=False):
    """A checkpoint laid out exactly as ``lm_fit_gpu`` writes it (``U, w, Woff, err2, history``
    + LM resume keys + ``mask``); ``legacy`` drops the version/config keys (old GPU files)."""

    uh, ww = gpu.normalize_state(u, w)
    cfg = lms.lm_config(R, B, N, mu, eps, cg, frozen, mask)
    keys = lms.lm_resume_keys(lam, step, uh, ww, cfg)
    if legacy:
        keys = {k: v for k, v in keys.items() if k in ("lm_lam", "lm_step", "lm_U", "lm_w")}
    hist = [(step, 1.0, 2.0)]
    gpu.save_state(path, uh, ww, np.zeros((R, C)), 1.0, hist, extra=gpu._with_mask(keys, mask))
    return _load(path)


class SchemaTests(unittest.TestCase):
    def test_config_defaults_and_version(self):
        cfg = lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, None)
        self.assertEqual(int(cfg["lm_version"]), lms.LM_STATE_VERSION)
        self.assertEqual(cfg["lm_frozen"].shape, (R, B))
        self.assertFalse(cfg["lm_frozen"].any())
        self.assertEqual(cfg["lm_mask"].shape, (R, B, N))
        self.assertTrue(cfg["lm_mask"].all())
        # no mask == an all-free float mask; float masks normalize to booleans
        same = lms.lm_config(R, B, N, 0.0, 1e-8, 40, np.zeros((R, B), bool),
                             np.ones((R, B, N)))
        lms.check_lm_config(cfg, same)

    def test_cpu_aliases_are_the_shared_schema(self):
        self.assertIs(cm._lm_config, lms.lm_config)
        self.assertIs(cm._check_lm_config, lms.check_lm_config)
        self.assertEqual(cm.LM_STATE_VERSION, lms.LM_STATE_VERSION)

    def test_gpu_style_round_trip_validates_every_field(self):
        mk, fz = _mask(), _frozen()
        _, u, w = _problem()
        with tempfile.TemporaryDirectory() as d:
            st = _gpu_style_ckpt(Path(d) / "g.npz", u, w, mu=1e-3, cg=30, frozen=fz, mask=mk)
        for k in ("U", "w", "Woff", "err2", "history", "mask", "lm_lam", "lm_step", "lm_U",
                  "lm_w", "lm_version", "lm_lambda_penalty", "lm_penalty_eps", "lm_cg_iters",
                  "lm_frozen", "lm_mask"):
            self.assertIn(k, st)
        self.assertEqual(int(st["lm_version"]), lms.LM_STATE_VERSION)
        self.assertEqual(st["lm_frozen"].dtype, np.bool_)
        np.testing.assert_array_equal(st["lm_mask"], mk)
        ok = lms.lm_config(R, B, N, 1e-3, 1e-8, 30, fz, mk)
        lms.check_lm_config(st, ok)
        for cfg, word in ((lms.lm_config(R, B, N, 0.0, 1e-8, 30, fz, mk), "lambda_penalty"),
                          (lms.lm_config(R, B, N, 1e-3, 1e-6, 30, fz, mk), "penalty_eps"),
                          (lms.lm_config(R, B, N, 1e-3, 1e-8, 60, fz, mk), "cg_iters"),
                          (lms.lm_config(R, B, N, 1e-3, 1e-8, 30, None, mk), "frozen"),
                          (lms.lm_config(R, B, N, 1e-3, 1e-8, 30, fz, None), "mask"),
                          (lms.lm_config(R, B + 1, N, 1e-3, 1e-8, 30, None, None), "frozen")):
            with self.assertRaisesRegex(ValueError, word):
                lms.check_lm_config(st, cfg)

    def test_unversioned_other_version_and_missing_keys_refused(self):
        _, u, w = _problem()
        cfg = lms.lm_config(R, B, N, 1e-3, 1e-8, 30, None, None)
        with tempfile.TemporaryDirectory() as d:
            legacy = _gpu_style_ckpt(Path(d) / "old.npz", u, w, legacy=True)
        with self.assertRaisesRegex(ValueError, "lm_version.*--lm-restart"):
            lms.check_lm_config(legacy, cfg)
        with self.assertRaisesRegex(ValueError, "version 3"):
            lms.check_lm_config({**cfg, "lm_version": np.asarray(3)}, cfg)
        partial = {k: v for k, v in cfg.items() if k != "lm_cg_iters"}
        with self.assertRaisesRegex(ValueError, "lacks cg_iters"):
            lms.check_lm_config(partial, cfg)


class CrossFitterResumeTests(unittest.TestCase):
    """GPU-style checkpoints continue on the CPU ``lm_fit`` (and vice versa, the CPU file has
    the same keys) under the same validation."""

    def setUp(self):
        self.m, self.u, self.w = _problem()

    def test_cpu_lm_continues_gpu_style_checkpoint(self):
        mk, fz = _mask(), _frozen()
        with tempfile.TemporaryDirectory() as d:
            st = _gpu_style_ckpt(Path(d) / "g.npz", self.u * mk, self.w, mu=1e-3, cg=30,
                                 frozen=fz, mask=mk)
        so: dict = {}
        _, _, e, hist = cm.lm_fit(self.m, st["U"], st["w"], 3, cg_iters=30, state=st,
                                  history=st["history"], state_out=so, lambda_penalty=1e-3,
                                  frozen=fz, mask=mk, every=1, **QUIET)
        self.assertTrue(np.isfinite(e))
        self.assertEqual(int(so["lm_step"]), 7 + 3)  # continued the stored step counter
        self.assertEqual([h[0] for h in hist], [7, 8, 9, 10])
        with self.assertRaisesRegex(ValueError, "lambda_penalty"):
            cm.lm_fit(self.m, st["U"], st["w"], 1, cg_iters=30, state=st, frozen=fz, mask=mk,
                      **QUIET)

    def test_cpu_lm_refuses_unversioned_gpu_checkpoint_unless_restarted(self):
        with tempfile.TemporaryDirectory() as d:
            st = _gpu_style_ckpt(Path(d) / "old.npz", self.u, self.w, mu=0.0, legacy=True)
        with self.assertRaisesRegex(ValueError, "lm_version"):
            cm.lm_fit(self.m, st["U"], st["w"], 1, cg_iters=30, state=st, **QUIET)
        so: dict = {}
        cm.lm_fit(self.m, st["U"], st["w"], 2, cg_iters=30, state=None, state_out=so, **QUIET)
        self.assertEqual(int(so["lm_step"]), 2)  # the explicit restart path: a new LM run

    def test_cpu_checkpoint_has_the_gpu_key_set(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "cpu.npz"
            cm.lm_fit(self.m, self.u, self.w, 2, cg_iters=30, ckpt=ck, every=1,
                      lambda_penalty=1e-3, **QUIET)
            cpu = _load(ck)
            gst = _gpu_style_ckpt(Path(d) / "g.npz", self.u, self.w, mu=1e-3, cg=30)
        lm_keys = lambda s: {k for k in s if k.startswith("lm_")}  # noqa: E731
        self.assertEqual(lm_keys(cpu), lm_keys(gst))
        lms.check_lm_config(cpu, lms.lm_config(R, B, N, 1e-3, 1e-8, 30, None, None))


def _cli():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import dfthcsos_gpu_fit as cli
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return cli


def _gpu_cli_args(init, *extra):
    """The parsed arguments ``scripts/dfthcsos_gpu_fit.py._prepare`` reads."""

    ap = argparse.Namespace(init=str(init), shape=None, method="lm", resume=False,
                            lm_restart=False, lambda_penalty=0.0, penalty_eps=1e-8,
                            lm_cg=60, drop_mask=False)
    for k, v in extra:
        setattr(ap, k, v)
    return ap


class SelectionTests(unittest.TestCase):
    def test_select_lm_state(self):
        cfg = lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, None)
        st = {"lm_lam": np.asarray(0.1), **cfg}
        legacy = {"lm_lam": np.asarray(0.1)}
        self.assertIs(lms.select_lm_state(st, resume=True, restart=False, cfg=cfg), st)
        self.assertIsNone(lms.select_lm_state(st, resume=False, restart=False, cfg=cfg))
        self.assertIsNone(lms.select_lm_state(st, resume=True, restart=True, cfg=cfg))
        self.assertIsNone(lms.select_lm_state({"U": 1}, resume=True, restart=False, cfg=cfg))
        self.assertIsNone(lms.select_lm_state(None, resume=True, restart=False, cfg=cfg))
        self.assertIsNone(lms.select_lm_state(legacy, resume=True, restart=True, cfg=cfg))
        with self.assertRaisesRegex(ValueError, "lm_version"):
            lms.select_lm_state(legacy, resume=True, restart=False, cfg=cfg)
        other = lms.lm_config(R, B, N, 1e-3, 1e-8, 40, None, None)
        with self.assertRaisesRegex(ValueError, "lambda_penalty"):
            lms.select_lm_state(st, resume=True, restart=False, cfg=other)

    def _args(self, init, *extra):
        return _gpu_cli_args(init, *extra)

    def test_cli_prepare_selects_and_validates_without_torch(self):
        cli = _cli()
        mk = _mask()
        _, u, w = _problem()
        with tempfile.TemporaryDirectory() as d:
            st = _gpu_style_ckpt(Path(d) / "g.npz", u * mk, w, mu=1e-3, cg=60, mask=mk)
            old = _gpu_style_ckpt(Path(d) / "old.npz", u, w, legacy=True)
        same = (("resume", True), ("lambda_penalty", 1e-3))
        *_, hist, mask, lm = cli._prepare(st, self._args("g", *same))
        self.assertIs(lm, st)
        np.testing.assert_array_equal(mask, mk)
        self.assertEqual(len(hist), 1)
        # no --resume: fresh start, no history
        *_, hist, _, lm = cli._prepare(st, self._args("g", ("lambda_penalty", 1e-3)))
        self.assertIsNone(lm)
        self.assertIsNone(hist)
        for extra, word in (((("resume", True),), "lambda_penalty"),
                            (same + (("lm_cg", 30),), "cg_iters"),
                            (same + (("penalty_eps", 1e-6),), "penalty_eps"),
                            (same + (("drop_mask", True),), "mask")):
            with self.assertRaisesRegex(SystemExit, word):
                cli._prepare(st, self._args("g", *extra))
        # --lm-restart: history kept, new LM run
        *_, hist, _, lm = cli._prepare(st, self._args("g", ("resume", True),
                                                      ("lm_restart", True)))
        self.assertIsNone(lm)
        self.assertEqual(len(hist), 1)
        # unversioned (old GPU) checkpoint: only through --lm-restart
        with self.assertRaisesRegex(SystemExit, "lm_version"):
            cli._prepare(old, self._args("old", ("resume", True)))
        *_, lm = cli._prepare(old, self._args("old", ("resume", True), ("lm_restart", True)))
        self.assertIsNone(lm)
        # adam/lbfgs ignore LM keys
        *_, lm = cli._prepare(old, self._args("old", ("resume", True), ("method", "adam")))
        self.assertIsNone(lm)

    def test_cli_main_fails_before_torch_and_target(self):
        cli = _cli()
        _, u, w = _problem()
        with tempfile.TemporaryDirectory() as d:
            _gpu_style_ckpt(Path(d) / "g.npz", u, w, mu=1e-3, cg=60)
            with mock.patch.object(gpu, "_torch", side_effect=AssertionError("torch touched")):
                with self.assertRaisesRegex(SystemExit, "lambda_penalty"):
                    cli.main(["--init", str(Path(d) / "g.npz"), "--resume", "--method", "lm",
                              "--steps", "1", "--out", str(Path(d) / "out")])
            self.assertFalse((Path(d) / "out").exists())


class StateMaskTests(unittest.TestCase):
    def test_recovers_from_either_key(self):
        mk = _mask()
        cfg = lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, mk)
        self.assertIsNone(lms.state_mask({"U": 1}))
        np.testing.assert_array_equal(lms.state_mask({"mask": mk}), mk)
        np.testing.assert_array_equal(lms.state_mask(cfg, (R, B, N)), mk)  # lm_mask only
        np.testing.assert_array_equal(lms.state_mask({**cfg, "mask": mk.astype(np.uint8)}), mk)
        # an all-free lm_mask is "no mask"; a top-level all-free mask stays as given
        self.assertIsNone(lms.state_mask(lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, None)))
        self.assertTrue(lms.state_mask({"mask": np.ones((R, B, N), bool)}).all())

    def test_disagreement_and_shape_refused(self):
        mk = _mask()
        nomask = lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, None)
        with self.assertRaisesRegex(ValueError, "disagree"):
            lms.state_mask({**nomask, "mask": mk})
        other = mk.copy()
        other[0, 0, 1] = False
        with self.assertRaisesRegex(ValueError, "disagree"):
            lms.state_mask({**lms.lm_config(R, B, N, 0.0, 1e-8, 40, None, other), "mask": mk})
        with self.assertRaisesRegex(ValueError, "does not match U"):
            lms.state_mask({"mask": mk}, (R, B, N + 1))


def _cpu_masked_ckpt(path, m, u, w, mk, *, mu=1e-3, cg=60, steps=3, top=True):
    """A masked checkpoint written by the CPU ``lm_fit`` itself; ``top=False`` strips the
    top-level ``mask`` (CPU files from before it was written: ``lm_mask`` only)."""

    cm.lm_fit(m, u, w, steps, cg_iters=cg, ckpt=path, every=1, lambda_penalty=mu, mask=mk,
              **QUIET)
    st = _load(path)
    if not top:
        st.pop("mask")
        np.savez(path, **st)
    return st


def _cpu_args(out, *extra):
    return cm._parser().parse_args(["--shape", f"{R},{B},{C}", "--init", "resume", "--out",
                                    str(out), "--lbfgs-iters", "0", *extra])


class MaskedCliRoundTripTests(unittest.TestCase):
    """Masked checkpoints through the CLI command paths: a CPU ``lm_fit`` checkpoint into the
    GPU CLI's ``_prepare`` and a GPU-style checkpoint into ``python -m vqcc.dfthcsos_compact
    --init resume`` (its data-free ``_prepare_resume`` and ``main`` on a mocked target)."""

    def setUp(self):
        self.m, self.u, self.w = _problem()
        self.mk = _mask()

    def _gpu_args(self, *extra):
        return _gpu_cli_args("cpu", ("resume", True), ("lambda_penalty", 1e-3), *extra)

    def test_cpu_lm_fit_checkpoint_carries_both_mask_keys(self):
        with tempfile.TemporaryDirectory() as d:
            st = _cpu_masked_ckpt(Path(d) / "c.npz", self.m, self.u, self.w, self.mk)
        np.testing.assert_array_equal(st["mask"], self.mk)
        np.testing.assert_array_equal(st["lm_mask"], self.mk)
        self.assertEqual(st["mask"].dtype, np.bool_)
        self.assertTrue(np.all(st["U"][~self.mk] == 0))

    def test_masked_cpu_checkpoint_into_gpu_cli(self):
        cli = _cli()
        for top in (True, False):
            with self.subTest(top_level_mask=top), tempfile.TemporaryDirectory() as d:
                st = _cpu_masked_ckpt(Path(d) / "c.npz", self.m, self.u, self.w, self.mk,
                                      top=top)
                self.assertEqual("mask" in st, top)
                *_, mask, lm = cli._prepare(st, self._gpu_args())
                self.assertIs(lm, st)  # continues: lm_mask validated against the mask
                np.testing.assert_array_equal(mask, self.mk)
                *_, mask, lm = cli._prepare(st, self._gpu_args(("lm_restart", True)))
                self.assertIsNone(lm)
                np.testing.assert_array_equal(mask, self.mk)  # restart keeps it pinned
                for meth in ("adam", "lbfgs"):
                    *_, mask, _ = cli._prepare(st, self._gpu_args(("method", meth)))
                    np.testing.assert_array_equal(mask, self.mk)
                with self.assertRaisesRegex(SystemExit, "mask"):
                    cli._prepare(st, self._gpu_args(("drop_mask", True)))
                *_, mask, lm = cli._prepare(st, self._gpu_args(("drop_mask", True),
                                                               ("lm_restart", True)))
                self.assertIsNone(mask)
                bad = {**st, "mask": np.ones_like(self.mk)}
                with self.assertRaisesRegex(SystemExit, "disagree"):
                    cli._prepare(bad, self._gpu_args())

    def test_masked_gpu_checkpoint_into_cpu_cli_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            st = _gpu_style_ckpt(Path(d) / "state.npz", self.u * self.mk, self.w, mu=1e-3,
                                 cg=60, mask=self.mk)
            lm_args = ("--lm-steps", "2", "--lm-cg", "60", "--lambda-penalty", "1e-3")
            got, mask, lm = cm._prepare_resume(_cpu_args(d, *lm_args), Path(d) / "state.npz")
            np.testing.assert_array_equal(mask, self.mk)
            self.assertEqual(set(lm), set(st))  # the file's LM state continues
            _, mask, lm = cm._prepare_resume(_cpu_args(d, *lm_args, "--lm-restart"),
                                             Path(d) / "state.npz")
            self.assertIsNone(lm)
            np.testing.assert_array_equal(mask, self.mk)
            _, mask, lm = cm._prepare_resume(_cpu_args(d, *lm_args, "--adam-steps", "5"),
                                             Path(d) / "state.npz")
            self.assertIsNone(lm)  # an Adam phase runs first: new LM run, mask kept
            np.testing.assert_array_equal(mask, self.mk)
            for extra, word in ((("--lambda-penalty", "0"), "lambda_penalty"),
                                (("--lm-cg", "40"), "cg_iters"),
                                (("--drop-mask",), "mask")):
                with self.assertRaisesRegex(SystemExit, word):
                    cm._prepare_resume(_cpu_args(d, *lm_args, *extra), Path(d) / "state.npz")
            _, mask, lm = cm._prepare_resume(_cpu_args(d, *lm_args, "--drop-mask",
                                                       "--lm-restart"), Path(d) / "state.npz")
            self.assertIsNone(mask)
            # no LM phase: the mask is still loaded (prune rounds / L-BFGS start from it)
            _, mask, lm = cm._prepare_resume(_cpu_args(d), Path(d) / "state.npz")
            self.assertIsNone(lm)
            np.testing.assert_array_equal(mask, self.mk)
        _, mask, lm = cm._prepare_resume(cm._parser().parse_args(
            ["--shape", "1,1,1", "--init", "df", "--out", "x"]), Path("/nonexistent"))
        self.assertIsNone(mask)

    def _main(self, d, *extra):
        target = (None, None, self.m)
        with mock.patch("vqcc.dfthcsos_fit.load_target", return_value=target) as lt:
            with mock.patch("builtins.print"):
                rc = cm.main(["--shape", f"{R},{B},{C}", "--init", "resume", "--out", str(d),
                              "--lbfgs-iters", "0", *extra])
        return rc, lt

    def test_masked_gpu_checkpoint_through_cpu_cli_main(self):
        lm_args = ("--lm-steps", "2", "--lm-cg", "60", "--lambda-penalty", "1e-3")
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "state.npz"
            _gpu_style_ckpt(ck, self.u * self.mk, self.w, mu=1e-3, cg=60, mask=self.mk)
            rc, _ = self._main(d, *lm_args)
            self.assertEqual(rc, 0)
            out = _load(ck)
            self.assertEqual(int(out["lm_step"]), 7 + 2)  # continued, not refused
            np.testing.assert_array_equal(out["mask"], self.mk)
            np.testing.assert_array_equal(out["lm_mask"], self.mk)
            self.assertTrue(np.all(out["U"][~self.mk] == 0))
            # --lm-restart keeps the components pinned (new LM run, mask in its objective)
            rc, _ = self._main(d, *lm_args, "--lm-restart")
            out = _load(ck)
            self.assertEqual(int(out["lm_step"]), 2)
            np.testing.assert_array_equal(out["lm_mask"], self.mk)
            np.testing.assert_array_equal(out["mask"], self.mk)
            self.assertTrue(np.all(out["U"][~self.mk] == 0))
            # and the CPU result goes back into the GPU CLI
            *_, mask, lm = _cli()._prepare(out, self._gpu_args())
            self.assertIs(lm, out)
            np.testing.assert_array_equal(mask, self.mk)
            # a mismatch fails before the target is loaded
            lt_calls = mock.Mock()
            with mock.patch("vqcc.dfthcsos_fit.load_target", lt_calls), \
                    self.assertRaisesRegex(SystemExit, "lambda_penalty"):
                cm.main(["--shape", f"{R},{B},{C}", "--init", "resume", "--out", d,
                         "--lm-steps", "1", "--lm-cg", "60"])
            lt_calls.assert_not_called()


if __name__ == "__main__":
    unittest.main()
