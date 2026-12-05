"""Data-free tests of vqcc/dfthcsos_gpu.py (torch port of the dfthcsos fit) on tiny N=7 problems.

``CompactParityTests`` compare the torch fitters with the numpy ones of
:mod:`vqcc.dfthcsos_compact` (torch CPU always, CUDA when available).

Without torch everything skips: under pytest the whole file (``importorskip``), under plain
unittest (CI installs requirements-baseline.txt only: no torch, no pytest) every class but the
no-torch import check.  The CUDA parity tests also skip when ``torch.cuda.is_available()`` is
False.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:  # pytest run: importorskip; plain unittest (CI, no pytest installed): SkipTest
    import pytest
except ImportError:  # pragma: no cover - depends on the environment
    pytest = None
if pytest is not None:
    torch = pytest.importorskip("torch")
else:
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
NEEDS_TORCH = unittest.skipIf(torch is None, "torch is not installed (requirements-gpu.txt)")

from vqcc import dfthcsos_fit as fit  # noqa: E402
from vqcc import dfthcsos_gpu as gpu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, B, C, N = 3, 5, 2, 7
CUDA = torch is not None and torch.cuda.is_available()


def _full_target(uh, w):
    """``M = sum_rc vec(X_rc) vec(X_rc)^T`` (exactly representable: zero residual)."""

    xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, w).reshape(-1, N * N)
    return xs.T @ xs


def _problem(seed=0, noise=0.05, pert=0.15):
    """Planted target plus symmetric noise and a perturbed starting point."""

    rng = np.random.default_rng(seed)
    u0 = gpu.unit_rows(rng.standard_normal((R, B, N)))
    w0 = rng.standard_normal((R, B, C))
    m = _full_target(u0, w0)
    a = rng.standard_normal(m.shape)
    m = m + noise * 0.5 * (a + a.T)
    u = u0 + pert * rng.standard_normal(u0.shape)
    w = w0 + pert * rng.standard_normal(w0.shape)
    return m, u, w


def _model(m, device="cpu", cg_dtype="float64"):
    fm = fit.FitModel(m, R, B, C)
    return fm, gpu.GPUModel(fm._packed_target(), fm.M2, R, B, C, device=device,
                            cg_dtype=cg_dtype)


def _rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


@NEEDS_TORCH
class ModelTests(unittest.TestCase):
    def test_fg_matches_fitmodel(self):
        m, u, w = _problem()
        fm, gm = _model(m)
        x = fm.pack(u, w)
        f0, g0 = fm.fg(x)
        f1, g1 = gm.fg(x)
        self.assertLess(abs(f1 - f0) / abs(f0), 1e-10)
        self.assertLess(_rel(g1, g0), 1e-10)
        self.assertEqual(g1.shape, g0.shape)
        self.assertEqual(g1.dtype, np.float64)

    def test_packed_target_on_device_matches_fitmodel(self):
        m, _, _ = _problem(noise=0.3)
        rng = np.random.default_rng(3)
        m = m + 0.1 * rng.standard_normal(m.shape)  # not pair-symmetric: the averaging matters
        fm = fit.FitModel(m, R, B, C)
        mp, m2 = gpu.packed_target_torch(m, "cpu")
        self.assertLess(_rel(mp.numpy(), fm._packed_target()), 1e-14)
        self.assertLess(_rel(gpu.packed_target_numpy(m), fm._packed_target()), 1e-15)
        self.assertAlmostEqual(m2 / fm.M2, 1.0, places=13)

    def test_vjp_jvp_adjoint_and_tangent(self):
        m, u, w = _problem(1)
        _, gm = _model(m)
        rng = np.random.default_rng(2)
        uh, wt = gm.t(gpu.unit_rows(u)), gm.t(w)
        k = gm.atoms(uh)
        du = gm.t(rng.standard_normal(uh.shape))
        du = du - uh * torch.sum(uh * du, dim=2, keepdim=True)  # tangent
        dw = gm.t(rng.standard_normal(wt.shape))
        gx = gm.t(rng.standard_normal((R * C, gm.P)))
        lhs = float(torch.sum(gm.jvp(uh, wt, k, du, dw) * gx))
        gu, gw = gm.vjp(uh, wt, k, gx)
        rhs = float(torch.sum(du * gu) + torch.sum(dw * gw))
        self.assertLess(abs(lhs - rhs) / abs(lhs), 1e-12)
        self.assertLess(float(torch.abs(torch.sum(uh * gu, dim=2)).max()), 1e-12)

    def test_gn_matvec_is_hessian_at_zero_residual(self):
        rng = np.random.default_rng(4)
        uh0 = gpu.unit_rows(rng.standard_normal((R, B, N)))
        w0 = rng.standard_normal((R, B, C))
        _, gm = _model(_full_target(uh0, w0))
        uh, w = gm.t(uh0), gm.t(w0)
        self.assertLess(gm.loss(uh, w), 1e-12 * gm.m2)  # Gram-trick roundoff only
        du = gm.t(rng.standard_normal(uh.shape))
        du = du - uh * torch.sum(uh * du, dim=2, keepdim=True)
        dw = gm.t(rng.standard_normal(w.shape))

        def grad(t):
            uu, ww = uh + t * du, w + t * dw
            _, _, gx = gm.loss_grad(uu, ww)
            gu, gw = gm.vjp(uu, ww, gm.atoms(uu), gx)
            return gu, gw

        h = 1e-5
        (pu, pw), (mu, mw) = grad(h), grad(-h)
        fd = torch.cat([((pu - mu) / (2 * h)).ravel(), ((pw - mw) / (2 * h)).ravel()])
        _, xp, _ = gm.loss_grad(uh, w)
        ctx = gm.gn_context(uh, w, xp, dtype=torch.float64)
        hu, hw = gm.gn_matvec(ctx, du, dw)
        hv = torch.cat([hu.ravel(), hw.ravel()])
        self.assertLess(_rel(hv.numpy(), fd.numpy()), 1e-7)
        # float32 matvec: same direction to single precision
        ctx32 = gm.gn_context(uh, w, xp, dtype=torch.float32)
        hu32, hw32 = gm.gn_matvec(ctx32, du.float(), dw.float())
        hv32 = torch.cat([hu32.ravel(), hw32.ravel()]).double()
        self.assertLess(_rel(hv32.numpy(), hv.numpy()), 1e-5)

    def test_rejects_fp32_loss_dtype(self):
        m, _, _ = _problem()
        fm = fit.FitModel(m, R, B, C)
        with self.assertRaises(ValueError):
            gpu.GPUModel(fm._packed_target(), fm.M2, R, B, C, device="cpu", dtype="float32")


@NEEDS_TORCH
class FitterTests(unittest.TestCase):
    def _lm(self, m, u, w, iters, **kw):
        fm = fit.FitModel(m, R, B, C)
        kw.setdefault("device", "cpu")
        return gpu.lm_fit_gpu(fm._packed_target(), fm.M2, u, w, iters, cg_iters=30,
                              log=lambda *_: None, **kw)

    def test_lm_decreases_loss_both_cg_dtypes(self):
        m, u, w = _problem(5)
        fm = fit.FitModel(m, R, B, C)
        e0 = fm.err_mha(u, w)
        for cgd in ("float64", "float32"):
            uu, ww, e, hist = self._lm(m, u, w, 15, cg_dtype=cgd, every=1)
            self.assertLess(e, 0.5 * e0, cgd)
            self.assertAlmostEqual(e, fm.err_mha(uu, ww), places=6)
            errs = [h[1] for h in hist]
            self.assertTrue(all(b <= a + 1e-12 for a, b in zip(errs, errs[1:])), cgd)
            np.testing.assert_allclose(np.linalg.norm(uu, axis=2), 1.0, atol=1e-12)

    def test_lm_frozen_rows_stay_exact(self):
        m, u, w = _problem(8)
        fm = fit.FitModel(m, R, B, C)
        frozen = np.zeros((R, B), bool)
        frozen[0, :3] = True
        frozen[2, 4] = True
        uh0, _ = gpu.normalize_state(u, w)
        for cgd in ("float64", "float32"):
            uu, ww, e, _ = self._lm(m, u, w, 10, cg_dtype=cgd, frozen=frozen)
            self.assertLess(e, fm.err_mha(u, w), cgd)
            # frozen vectors: bit-identical up to the normalize_state sign convention
            np.testing.assert_allclose(np.abs(uu[frozen]), np.abs(uh0[frozen]), rtol=0, atol=1e-15)
            self.assertGreater(float(np.abs(np.abs(uu[~frozen]) - np.abs(uh0[~frozen])).max()), 1e-3)
            self.assertGreater(float(np.abs(ww - w).max()), 1e-3)  # weights of all rows move

    def test_lm_checkpoint_resume_equals_uninterrupted(self):
        m, u, w = _problem(6)
        full = self._lm(m, u, w, 6)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "state.npz"
            out1: dict = {}
            uu, ww, _, hist = self._lm(m, u, w, 3, ckpt=ck, every=3, state_out=out1)
            with np.load(ck) as z:
                st = {k: z[k] for k in z.files}
            for key in ("U", "w", "Woff", "err2", "history", "lm_lam", "lm_step", "lm_U", "lm_w"):
                self.assertIn(key, st)
            self.assertEqual(int(st["lm_step"]), 3)
            res = self._lm(m, st["U"], st["w"], 3, state=st, history=st["history"])
        np.testing.assert_allclose(res[0], full[0], atol=1e-12)
        np.testing.assert_allclose(res[1], full[1], atol=1e-12)
        self.assertAlmostEqual(res[2], full[2], places=10)
        self.assertEqual([h[0] for h in res[3]], [3, 6])

    def test_lm_checkpoint_versioned_and_resumable_both_ways(self):
        """GPU LM checkpoints carry the shared versioned schema (vqcc.dfthcsos_lmstate): the CPU
        ``lm_fit`` continues them, the GPU continues CPU ones, both refuse a changed objective
        and an unversioned file (only ``state=None`` / ``--lm-restart`` reuses it)."""

        from vqcc import dfthcsos_compact as cm
        from vqcc import dfthcsos_lmstate as lms

        m, u, w = _problem(10)
        fz = np.zeros((R, B), bool)
        fz[1, 2] = True
        kw = dict(lambda_penalty=1e-3, frozen=fz)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "gpu.npz"
            self._lm(m, u, w, 3, ckpt=ck, every=3, **kw)
            with np.load(ck) as z:
                st = {k: z[k] for k in z.files}
            self.assertEqual(int(st["lm_version"]), lms.LM_STATE_VERSION)
            lms.check_lm_config(st, lms.lm_config(R, B, N, 1e-3, 1e-8, 30, fz, None))
            # GPU -> CPU
            so: dict = {}
            cm.lm_fit(m, st["U"], st["w"], 2, cg_iters=30, state=st, state_out=so,
                      log=lambda *_: None, **kw)
            self.assertEqual(int(so["lm_step"]), 5)
            # GPU -> GPU: changed objective refused
            for bad, word in ((dict(lambda_penalty=0.0, frozen=fz), "lambda_penalty"),
                              (dict(lambda_penalty=1e-3), "frozen"),
                              (dict(lambda_penalty=1e-3, frozen=fz, penalty_eps=1e-6),
                               "penalty_eps")):
                with self.assertRaisesRegex(ValueError, word):
                    self._lm(m, st["U"], st["w"], 1, state=st, **bad)
            # CPU -> GPU
            ck2 = Path(tmp) / "cpu.npz"
            cm.lm_fit(m, u, w, 3, cg_iters=30, ckpt=ck2, every=3, log=lambda *_: None, **kw)
            with np.load(ck2) as z:
                st2 = {k: z[k] for k in z.files}
            out: dict = {}
            self._lm(m, st2["U"], st2["w"], 2, state=st2, state_out=out, **kw)
            self.assertEqual(int(out["lm_step"]), 5)
            with self.assertRaisesRegex(ValueError, "cg_iters"):
                gpu.lm_fit_gpu(fit.FitModel(m, R, B, C)._packed_target(), fit.FitModel(
                    m, R, B, C).M2, u, w, 1, cg_iters=31, state=st2, device="cpu",
                    log=lambda *_: None, **kw)
            # unversioned (pre-schema GPU) state: refused, explicit restart only
            legacy = {k: st[k] for k in ("lm_lam", "lm_step", "lm_U", "lm_w")}
            with self.assertRaisesRegex(ValueError, "lm_version"):
                self._lm(m, u, w, 1, state=legacy, **kw)
            self._lm(m, st["U"], st["w"], 1, state=None, **kw)

    def test_lm_penalty_and_mask(self):
        m, u, w = _problem(7)
        fm = fit.FitModel(m, R, B, C)
        _, w_plain, _, _ = self._lm(m, u, w, 10)
        _, w_pen, e_pen, _ = self._lm(m, u, w, 10, lambda_penalty=1e-2)
        lam = lambda ww: float(np.sum(np.abs(ww).sum(axis=1) ** 2))  # noqa: E731
        self.assertLess(lam(w_pen), lam(w_plain))
        self.assertLess(e_pen, fm.err_mha(u, w))
        mask = np.ones((R, B, N), bool)
        mask[:, :, -2:] = False
        uu, _, e, _ = self._lm(m, u, w, 8, mask=mask)
        self.assertEqual(float(np.abs(uu[~mask]).max()), 0.0)
        self.assertTrue(np.isfinite(e))

    def test_adam_and_lbfgs_decrease_loss(self):
        m, u, w = _problem(8)
        fm = fit.FitModel(m, R, B, C)
        mp = fm._packed_target()
        e0 = fm.err_mha(u, w)
        out: dict = {}
        uu, ww, e, hist = gpu.adam_fit_gpu(mp, fm.M2, u, w, 200, lr=1e-2, every=50,
                                           device="cpu", log=lambda *_: None, state_out=out)
        self.assertLess(e, e0)
        self.assertAlmostEqual(e, fm.err_mha(uu, ww), places=6)
        self.assertEqual(int(out["adam_t"]), 200)
        uu, ww, e2, _ = gpu.lbfgs_fit_gpu(mp, fm.M2, u, w, 200, chunk=100, device="cpu",
                                          log=lambda *_: None)
        self.assertLess(e2, 0.5 * e0)
        self.assertAlmostEqual(e2, fm.err_mha(uu, ww), places=6)

    def test_adam_resume_equals_uninterrupted(self):
        import shutil

        m, u, w = _problem(9)
        fm = fit.FitModel(m, R, B, C)
        mp = fm._packed_target()
        kw = dict(lr=1e-2, device="cpu")
        full = gpu.adam_fit_gpu(mp, fm.M2, u, w, 40, every=20, log=lambda *_: None, **kw)
        with tempfile.TemporaryDirectory() as tmp:
            ck, ck20 = Path(tmp) / "state.npz", Path(tmp) / "step20.npz"

            def grab(msg):  # logged before the step-40 save: ck still holds step 20 ("crash")
                if "adam step 40 " in msg:
                    shutil.copy(ck, ck20)

            gpu.adam_fit_gpu(mp, fm.M2, u, w, 40, every=20, ckpt=ck, log=grab, **kw)
            with np.load(ck20) as z:
                st = {k: z[k] for k in z.files}
        self.assertEqual((int(st["adam_t"]), int(st["adam_total"])), (20, 40))
        res = gpu.adam_fit_gpu(mp, fm.M2, st["U"], st["w"], 40, every=20, state=st,
                               history=st["history"], log=lambda *_: None, **kw)
        np.testing.assert_allclose(res[0], full[0], atol=1e-12)
        np.testing.assert_allclose(res[1], full[1], atol=1e-12)
        self.assertAlmostEqual(res[2], full[2], places=10)


@unittest.skipUnless(CUDA, "needs a CUDA device")
class CudaParityTests(unittest.TestCase):
    def test_fg_cuda_matches_fitmodel_and_cpu(self):
        m, u, w = _problem(10)
        fm, gc = _model(m, device="cuda")
        x = fm.pack(u, w)
        f0, g0 = fm.fg(x)
        f1, g1 = gc.fg(x)
        self.assertLess(abs(f1 - f0) / abs(f0), 1e-10)
        self.assertLess(_rel(g1, g0), 1e-10)

    def test_lm_cuda_matches_torch_cpu(self):
        m, u, w = _problem(11)
        fm = fit.FitModel(m, R, B, C)
        mp = fm._packed_target()
        run = lambda dev, cg, cgd="float64": gpu.lm_fit_gpu(  # noqa: E731
            mp, fm.M2, u, w, 5, device=dev, cg_iters=cg, cg_dtype=cgd, every=1,
            log=lambda *_: None)
        # short CG: same algorithm, different reduction order -> roundoff-level agreement
        cpu, cud = run("cpu", 10), run("cuda", 10)
        self.assertEqual(len(cpu[3]), len(cud[3]))
        for a, b in zip(cpu[3], cud[3]):
            self.assertLess(abs(a[1] - b[1]) / a[1], 1e-8)
        np.testing.assert_allclose(cud[1], cpu[1], rtol=1e-6, atol=1e-9)
        # long CG reaches the near-singular (column-gauge) directions, which amplify roundoff
        cpu, cud = run("cpu", 30), run("cuda", 30)
        for a, b in zip(cpu[3], cud[3]):
            self.assertLess(abs(a[1] - b[1]) / a[1], 1e-3)
        c32 = run("cuda", 30, "float32")
        self.assertLess(abs(c32[2] - cpu[2]) / cpu[2], 0.05)


DEVICES = ("cpu", "cuda") if CUDA else ("cpu",)
QUIET = dict(log=lambda *_: None)  # noqa: C408


def _mask(seed=12):
    """Pinned components in a few rows (each row keeps >= 3 free components)."""

    rng = np.random.default_rng(seed)
    mask = np.ones((R, B, N), bool)
    for rr, bb in [(0, 1), (1, 3), (2, 0), (2, 4)]:
        mask[rr, bb, rng.choice(N, size=3, replace=False)] = False
    return mask


@NEEDS_TORCH
class CompactParityTests(unittest.TestCase):
    """``lm_fit_gpu`` (fp64 CG; torch CPU and, if present, CUDA) against the numpy fitters of
    :mod:`vqcc.dfthcsos_compact` on a small synthetic problem: same algorithm, so the err2
    trajectory and the iterate agree to roundoff with a short CG."""

    STEPS, CG = 4, 6

    @classmethod
    def setUpClass(cls):
        from vqcc import dfthcsos_compact as compact

        cls.compact = compact
        cls.m, cls.u, cls.w = _problem(13)
        cls.fm = fit.FitModel(cls.m, R, B, C)
        cls.mp = cls.fm._packed_target()

    def _cpu_lm(self, **kw):
        return self.compact.lm_fit(self.m, self.u, self.w, self.STEPS, cg_iters=self.CG,
                                   every=1, model=self.fm, **QUIET, **kw)

    def _gpu_lm(self, device, **kw):
        return gpu.lm_fit_gpu(self.mp, self.fm.M2, self.u, self.w, self.STEPS,
                              cg_iters=self.CG, cg_dtype="float64", every=1, device=device,
                              **QUIET, **kw)

    def _same(self, ref, res, what):
        self.assertEqual([h[0] for h in ref[3]], [h[0] for h in res[3]], what)
        for a, b in zip(ref[3], res[3]):
            self.assertLess(abs(a[1] - b[1]) / a[1], 1e-9, what)
        self.assertLess(abs(ref[2] - res[2]) / ref[2], 1e-9, what)
        np.testing.assert_allclose(res[0], ref[0], rtol=0, atol=1e-8, err_msg=what)
        np.testing.assert_allclose(res[1], ref[1], rtol=1e-8, atol=1e-8, err_msg=what)

    def test_lm_matches_compact_lm_fit(self):
        ref = self._cpu_lm()
        self.assertLess(ref[2], 0.9 * self.fm.err_mha(self.u, self.w))  # it does move
        for dev in DEVICES:
            self._same(ref, self._gpu_lm(dev), dev)

    def test_lm_mask_matches_compact_lm_fit(self):
        mask = _mask()
        ref = self._cpu_lm(mask=mask)
        self.assertEqual(float(np.abs(ref[0][~mask]).max()), 0.0)
        for dev in DEVICES:
            res = self._gpu_lm(dev, mask=mask)
            self._same(ref, res, dev)
            self.assertEqual(float(np.abs(res[0][~mask]).max()), 0.0, dev)

    def test_lm_no_frozen_rows_is_plain_lm(self):
        # frozen=all-False runs the frozen code path (masks of ones) and must not change it
        ref = self._cpu_lm(mask=_mask())
        for dev in DEVICES:
            self._same(ref, self._gpu_lm(dev, mask=_mask(), frozen=np.zeros((R, B), bool)),
                       dev)

    def test_lm_frozen_cpu_cuda_parity(self):
        if not CUDA:
            self.skipTest("needs a CUDA device")
        frozen = np.zeros((R, B), bool)
        frozen[0, :2] = frozen[1, 4] = True
        a, b = (self._gpu_lm(dev, frozen=frozen, mask=_mask()) for dev in ("cpu", "cuda"))
        self._same(a, b, "frozen cpu/cuda")
        np.testing.assert_array_equal(np.abs(a[0][frozen]), np.abs(b[0][frozen]))

    def test_adam_mask_matches_compact_adam_fit(self):
        mask = _mask(14)
        kw = dict(lr=1e-2, every=10, mask=mask, **QUIET)
        ref = self.compact.adam_fit(self.m, self.u, self.w, 30, model=self.fm, **kw)
        for dev in DEVICES:
            res = gpu.adam_fit_gpu(self.mp, self.fm.M2, self.u, self.w, 30, device=dev, **kw)
            self._same(ref, res, dev)
            self.assertEqual(float(np.abs(res[0][~mask]).max()), 0.0, dev)

    def test_lbfgs_mask_matches_compact_lbfgs_fit(self):
        mask = _mask(15)
        kw = dict(chunk=5, mask=mask, **QUIET)
        ref = self.compact.lbfgs_fit(self.m, self.u, self.w, 10, model=self.fm, **kw)
        for dev in DEVICES:
            res = gpu.lbfgs_fit_gpu(self.mp, self.fm.M2, self.u, self.w, 10, device=dev, **kw)
            # SciPy line searches on roundoff-different gradients: looser than the LM
            self.assertEqual([h[0] for h in ref[3]], [h[0] for h in res[3]], dev)
            self.assertLess(abs(ref[2] - res[2]) / ref[2], 1e-6, dev)
            np.testing.assert_allclose(res[0], ref[0], atol=1e-6, err_msg=dev)
            self.assertEqual(float(np.abs(res[0][~mask]).max()), 0.0, dev)


@NEEDS_TORCH
class MaskCheckpointTests(unittest.TestCase):
    """``mask`` is pinned by every fitter, saved in every checkpoint (key and meaning of
    ``python -m vqcc.dfthcsos_compact``) and carried through the GPU CLI."""

    def setUp(self):
        self.m, self.u, self.w = _problem(16)
        self.fm = fit.FitModel(self.m, R, B, C)
        self.mask = _mask(17)

    def _check(self, path):
        with np.load(path) as z:
            self.assertIn("mask", z.files)
            np.testing.assert_array_equal(z["mask"], self.mask)
            self.assertEqual(z["mask"].dtype, np.bool_)
            self.assertEqual(float(np.abs(z["U"][~self.mask]).max()), 0.0)

    def test_fitter_checkpoints_carry_mask(self):
        mp, m2 = self.fm._packed_target(), self.fm.M2
        with tempfile.TemporaryDirectory() as tmp:
            for name, fn in (
                    ("lm", lambda ck: gpu.lm_fit_gpu(mp, m2, self.u, self.w, 3, cg_iters=5,
                                                     every=1, ckpt=ck, mask=self.mask,
                                                     device="cpu", **QUIET)),
                    ("adam", lambda ck: gpu.adam_fit_gpu(mp, m2, self.u, self.w, 20, every=10,
                                                         ckpt=ck, mask=self.mask,
                                                         device="cpu", **QUIET)),
                    ("lbfgs", lambda ck: gpu.lbfgs_fit_gpu(mp, m2, self.u, self.w, 10,
                                                           chunk=5, ckpt=ck, mask=self.mask,
                                                           device="cpu", **QUIET))):
                ck = Path(tmp) / f"{name}.npz"
                fn(ck)
                self._check(ck)
            ck = Path(tmp) / "nomask.npz"
            gpu.lm_fit_gpu(mp, m2, self.u, self.w, 2, cg_iters=5, ckpt=ck, device="cpu", **QUIET)
            with np.load(ck) as z:
                self.assertNotIn("mask", z.files)

    def test_bad_mask_shape_rejected(self):
        with self.assertRaises(ValueError):
            gpu.lm_fit_gpu(self.fm._packed_target(), self.fm.M2, self.u, self.w, 1,
                           mask=self.mask[:, :, :-1], device="cpu", **QUIET)

    def test_cli_keeps_mask_for_every_method(self):
        from unittest import mock

        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import dfthcsos_gpu_fit as cli
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        target = (None, None, self.m)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(fit, "load_target", return_value=target):
            init = Path(tmp) / "pruned.npz"
            uh = gpu.unit_rows(gpu.unit_rows(self.u) * self.mask)
            gpu.save_state(init, uh, self.w, np.zeros((R, C)), 0.0, [],
                           extra={"mask": self.mask})
            for method in ("lm", "adam", "lbfgs"):
                out = Path(tmp) / method
                argv = ["--init", str(init), "--method", method, "--steps", "4", "--device",
                        "cpu", "--lm-cg", "5", "--ckpt-every", "2", "--chunk", "2",
                        "--out", str(out)]
                with mock.patch("builtins.print"):
                    self.assertEqual(cli.main(argv), 0)
                self._check(out / "state.npz")
                self.assertIn("pinned to zero", (out / "fit.log").read_text())
            # resume of the LM state keeps the mask; --drop-mask unpins
            out = Path(tmp) / "lm"
            with mock.patch("builtins.print"):
                cli.main(["--init", str(out / "state.npz"), "--resume", "--method", "lm",
                          "--steps", "2", "--device", "cpu", "--lm-cg", "5", "--out", str(out)])
            self._check(out / "state.npz")
            out2 = Path(tmp) / "unpinned"
            with mock.patch("builtins.print"):
                cli.main(["--init", str(init), "--drop-mask", "--method", "lm", "--steps", "3",
                          "--device", "cpu", "--lm-cg", "5", "--out", str(out2)])
            with np.load(out2 / "state.npz") as z:
                self.assertNotIn("mask", z.files)
                self.assertGreater(float(np.abs(z["U"][~self.mask]).min()), 0.0)


@NEEDS_TORCH
class GNMatvecApiTests(unittest.TestCase):
    def test_damped_matvec_needs_explicit_diagonal(self):
        m, u, w = _problem(18)
        _, gm = _model(m)
        uh, wt = gm.t(gpu.unit_rows(u)), gm.t(w)
        _, xp, _ = gm.loss_grad(uh, wt)
        rng = np.random.default_rng(19)
        du, dw = gm.t(rng.standard_normal(uh.shape)), gm.t(rng.standard_normal(wt.shape))
        ctx = gm.gn_context(uh, wt, xp, dtype=torch.float64)
        h0u, h0w = gm.gn_matvec(ctx, du, dw)  # lam = 0 needs no diagonal
        with self.assertRaisesRegex(ValueError, "du_diag"):
            gm.gn_matvec(ctx, du, dw, 0.5)
        with self.assertRaises(ValueError):
            gm.gn_context(uh, wt, xp, dtype=torch.float64, du_diag=torch.ones_like(uh))
        du_d, dw_d = gm.t(rng.random(uh.shape)), gm.t(rng.random(wt.shape))
        ctx = gm.gn_context(uh, wt, xp, dtype=torch.float64, du_diag=du_d, dw_diag=dw_d)
        hu, hw = gm.gn_matvec(ctx, du, dw, 0.5)
        np.testing.assert_allclose(hu.numpy(), (h0u + 0.5 * du_d * du).numpy(), rtol=1e-14)
        np.testing.assert_allclose(hw.numpy(), (h0w + 0.5 * dw_d * dw).numpy(), rtol=1e-14)
        # scalars broadcast (a plain lam * I damping)
        ctx = gm.gn_context(uh, wt, xp, dtype=torch.float64, du_diag=1.0, dw_diag=1.0)
        hu, _ = gm.gn_matvec(ctx, du, dw, 0.5)
        np.testing.assert_allclose(hu.numpy(), (h0u + 0.5 * du).numpy(), rtol=1e-14)


def _sweep_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dfthcsos_gpu_sweep", ROOT / "scripts" / "dfthcsos_gpu_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SweepPhaseTests(unittest.TestCase):
    """``run_phase`` of the sweep driver with a fake fitter (no torch, no data)."""

    KW = {"max_steps": 2000, "chunk": 50, "win": 300, "rel": 0.003}

    @staticmethod
    def _fake(stall_at=None):
        def step(n, st, hist):
            s0 = int(st["lm"]["lm_step"]) if st.get("lm") is not None else 0
            s1, lam = s0 + n, 1e-3
            if stall_at is not None and s0 < stall_at <= s1:  # the fitter gives up early
                s1, lam = stall_at, 2e6
            return {"lm_step": s1, "lm_lam": lam}, 1.0 + 10.0 / (1.0 + s1), hist
        return step

    def _run(self, st, errs, saved, stop_after=None):
        mod = _sweep_module()

        class Stop(Exception):
            pass

        def on_chunk(so, e, hist, errs_, st_):
            saved.append((dict(so), list(errs_)))
            if stop_after is not None and len(saved) == stop_after:
                raise Stop

        try:
            return mod.run_phase(self._fake(), on_chunk, st, None, errs, **self.KW)
        except Stop:
            return None

    def test_resumed_phase_ends_like_uninterrupted(self):
        full: list = []
        ref = self._run({"lm": None}, [(0, 11.0)], full)
        self.assertEqual(ref[1], "plateau")
        self.assertLess(ref[0], self.KW["max_steps"])
        for cut in (1, 3, 7, len(full) - 1):
            part: list = []
            self.assertIsNone(self._run({"lm": None}, [(0, 11.0)], part, stop_after=cut))
            so, errs = part[-1]  # what the checkpoint holds (lm state + phase_errs)
            got = self._run({"lm": so}, errs, [])
            self.assertEqual(got[:2], ref[:2], cut)

    def test_terminal_checkpoint_is_not_replayed(self):
        """Interrupted after saving the chunk that ended the phase (before ``fit_<k>.npz``):
        the resume ends with the same steps and reason without running another chunk."""

        mod = _sweep_module()

        def no_step(n, st, hist):
            raise AssertionError("resumed a finished phase")

        full: list = []
        ref = self._run({"lm": None}, [(0, 11.0)], full)
        self.assertEqual(ref[1], "plateau")
        so, errs = full[-1]
        got = mod.run_phase(no_step, lambda *a: self.fail("checkpointed again"), {"lm": so},
                            None, errs, **self.KW)
        self.assertEqual(got[:2], ref[:2])

        saved: list = []
        ref = mod.run_phase(self._fake(stall_at=120), lambda so, e, h, errs_, st: saved.append(
            (dict(so), list(errs_))), {"lm": None}, None, None, **self.KW)
        self.assertEqual(ref[:2], (120, "lm_stalled"))
        so, errs = saved[-1]
        got = mod.run_phase(no_step, lambda *a: self.fail("checkpointed again"), {"lm": so},
                            None, errs, **self.KW)
        self.assertEqual(got[:2], ref[:2])

        # max_steps reached without stall/plateau: resume at the cap also runs nothing
        kw = {**self.KW, "max_steps": 100}
        saved = []
        ref = mod.run_phase(self._fake(), lambda so, e, h, errs_, st: saved.append(
            (dict(so), list(errs_))), {"lm": None}, None, None, **kw)
        self.assertEqual(ref[:2], (100, "max_steps"))
        so, errs = saved[-1]
        got = mod.run_phase(no_step, lambda *a: self.fail("checkpointed again"), {"lm": so},
                            None, errs, **kw)
        self.assertEqual(got[:2], ref[:2])

    def test_lm_step_from_fitter_is_authoritative(self):
        mod = _sweep_module()
        saved: list = []
        done, reason, _ = mod.run_phase(
            self._fake(stall_at=120), lambda so, *a: saved.append(dict(so)), {"lm": None},
            None, None, **self.KW)
        self.assertEqual((done, reason), (120, "lm_stalled"))
        self.assertEqual([s["lm_step"] for s in saved], [50, 100, 120])


    def test_min_steps_holds_plateau_while_err2_rises(self):
        """A penalty phase: err2 first rises (mu starts), then falls.  Without ``min_steps``
        the rise reads as a plateau after ``win`` steps; with it the phase runs on, and a
        resumed phase still ends where the uninterrupted one does."""

        mod = _sweep_module()

        def step(n, st, hist):
            s0 = int(st["lm"]["lm_step"]) if st.get("lm") is not None else 0
            s1 = s0 + n
            e = 5.0 + 2.0 * min(s1, 400) / 400 - 4.0 * (1.0 - np.exp(-max(0, s1 - 400) / 300))
            return {"lm_step": s1, "lm_lam": 1e-3}, e, hist

        kw = {**self.KW, "max_steps": 3000}
        early = mod.run_phase(step, lambda *a: None, {"lm": None}, None, [(0, 5.0)], **kw)
        self.assertEqual(early[:2], (300, "plateau"))
        full: list = []
        ref = mod.run_phase(step, lambda so, e, h, errs_, st: full.append(
            (dict(so), list(errs_))), {"lm": None}, None, [(0, 5.0)], **kw, min_steps=600)
        self.assertGreater(ref[0], 600)
        self.assertEqual(ref[1], "plateau")
        for cut in (2, 8, 11):  # resume before and after min_steps
            so, errs = full[cut]
            got = mod.run_phase(step, lambda *a: None, {"lm": so}, None, errs, **kw,
                                min_steps=600)
            self.assertEqual(got[:2], ref[:2], cut)
        # the stall check is not held back by min_steps
        stalled = mod.run_phase(self._fake(stall_at=120), lambda *a: None, {"lm": None}, None,
                                None, **self.KW, min_steps=600)
        self.assertEqual(stalled[:2], (120, "lm_stalled"))


class SweepDriverTests(unittest.TestCase):
    """Data-free checks of the sweep driver's optional research stages and file plumbing."""

    def test_research_api(self):
        mod = _sweep_module()
        self.assertIs(mod.research_api("dfthcsos_gpu", "lm_fit_gpu", stage="x"),
                      gpu.lm_fit_gpu)
        self.assertIs(mod.research_api("dfthcsos_gpu", stage="x"), gpu)
        with self.assertRaises(SystemExit) as cm:
            mod.research_api("dfthcsos_no_such_module_xyz", "f", stage="polish")
        self.assertIn("vqcc.dfthcsos_no_such_module_xyz.f", str(cm.exception))
        self.assertIn("stage polish", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            mod.research_api("dfthcsos_gpu", "no_such_function_xyz", stage="lmq")
        self.assertIn("no_such_function_xyz", str(cm.exception))

    def _main(self, out, *extra):
        mod = _sweep_module()
        return mod, mod.main(["--shape", "2,3,2", "--src", str(Path(out) / "none.npz"),
                              "--out", str(out), "--device", "cpu", *extra])

    def test_missing_research_stage_fails_before_any_work(self):
        import importlib.util

        from vqcc import dfthcsos_compact as cmp

        have = {"lmq": hasattr(cmp, "lm_quantize"),
                "polish": importlib.util.find_spec("vqcc.dfthcsos_polish") is not None}
        if all(have.values()):
            self.skipTest("a research tree: both research APIs are present")
        with tempfile.TemporaryDirectory() as tmp:
            for stage, api, grid in (("lmq", "lm_quantize", "grid_b8.npz"),
                                     ("polish", "hard_grid_descent", "grid_b8_pol.npz")):
                if have[stage]:
                    continue
                out = Path(tmp) / stage
                with self.assertRaises(SystemExit) as cm:
                    self._main(out, "--stages", f"init,fit,{stage}")
                self.assertIn(api, str(cm.exception))
                self.assertFalse((out / "init.npz").exists())  # init did not run
                # the stage's output exists: a reuse, no research API needed
                np.savez(out / grid, U=np.zeros(1))
                self.assertEqual(self._main(out, "--stages", stage)[1], 0)

    def test_table_stage_without_grids_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            _, rc = self._main(out, "--stages", "table")
            self.assertEqual(rc, 0)
            log = (out / "sweep.log").read_text()
            self.assertIn("table b8: no grid_b8.npz, skipped", log)
            self.assertIn("table b8_pol: no grid_b8_pol.npz, skipped", log)
            res = out / "results.json"  # nothing recorded (written only when a stage records)
            self.assertFalse(res.exists() and "table_b8" in res.read_text())

    def test_official_tree_from_baseline_npz(self):
        mod = _sweep_module()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "data" / "sample_submission" / "dfthcsos"
            base.mkdir(parents=True)
            edges = np.array([[0, 1], [1, 2], [1, 3]], dtype=np.int32)
            np.savez(base / "submission.npz", tree_edges=edges, other=np.ones(2))
            args = mod.argparse.Namespace(out=str(Path(tmp) / "run"), shape="2,3,2",
                                          data_dir=str(Path(tmp) / "data"))
            run = mod.Run(args)
            tree = run.official_tree()
            self.assertEqual(tree.dtype, np.int64)
            np.testing.assert_array_equal(tree, edges)

    def test_table_cmd_options_known_to_compact_table(self):
        """Every option the table stage passes is one ``dfthcsos_compact_table.py --help`` lists
        (data-free: the script is only asked for its help text)."""
        import re

        mod = _sweep_module()
        with tempfile.TemporaryDirectory() as tmp:
            args = mod.argparse.Namespace(out=str(Path(tmp) / "run"), shape="2,3,2",
                                          data_dir=str(Path(tmp) / "data"), brot=8)
            run = mod.Run(args)
            f, t, r = (run.out / n for n in ("grid_b8_fac.npz", "table_b8.npz", "table_b8.json"))
            cmd = run._table_cmd(f, t, r)
        self.assertEqual(Path(cmd[1]).name, "dfthcsos_compact_table.py")
        opts = [c for c in cmd[2:] if c.startswith("--")]
        self.assertEqual(opts, ["--brot", "--out", "--report", "--data-dir"])
        help_text = subprocess.run(
            [sys.executable, cmd[1], "--help"], capture_output=True, text=True, check=True,
            cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT))).stdout
        listed = set(re.findall(r"--[a-z][a-z0-9-]*", help_text))
        for opt in opts:
            self.assertIn(opt, listed)

    def test_lmq_resumes_from_its_checkpoint(self):
        """The lmq stage passes an existing ``lmq_b<brot>_ckpt.npz`` to ``lm_quantize`` as
        ``state=`` (fresh start without one); a state the quantizer rejects is an error, not a
        silent restart (data-free: fake quantizer and model)."""
        from unittest import mock

        mod = _sweep_module()
        r, b, c, n = 2, 3, 2, 4
        u = np.ones((r, b, n)) / 2.0
        w = np.ones((r, b, c))
        seen: list = []

        def fake_lmq(m, uu, ww, tree, brot, *, ckpt=None, state=None, **kw):
            seen.append(state)
            if state is not None and int(state["lmq_brot"]) != brot:
                raise ValueError("lm_quantize state was written with a different configuration")
            return uu, ww, np.zeros((r, b, n - 1), np.int64), 1.0, []

        def no_state_lmq(m, uu, ww, tree, brot, *, ckpt=None, **kw):
            raise AssertionError("must not restart over an existing checkpoint")

        class FakeModel:
            m2 = 1.0

            @staticmethod
            def err_mha(uu, ww):
                return 1.0

        def run_in(out, quantizer):
            args = mod.argparse.Namespace(
                out=str(out), shape=f"{r},{b},{c}", data_dir=None, brot=8, lmq_from="fit.npz",
                lmq_mu=1e-7, lmq_stages=4, lmq_steps=2, lmq_cg=3, lmq_cg_dtype="float32",
                aware=2, polish_rounds=0, polish_frac=0.05, lmq_wfinal=0)
            run = mod.Run(args)
            np.savez(run.out / "fit.npz", U=u, w=w, Woff=np.zeros((r, c)))
            run._model = FakeModel()
            run.official_tree = lambda: np.array([[0, 1], [1, 2], [1, 3]], np.int64)
            with mock.patch.object(mod, "research_api", return_value=quantizer), \
                    mock.patch("builtins.print"):
                run.stage_lmq()
            return run

        with tempfile.TemporaryDirectory() as tmp:
            run = run_in(Path(tmp) / "fresh", fake_lmq)
            self.assertIsNone(seen.pop())
            self.assertTrue((run.out / "grid_b8.npz").exists())

            out = Path(tmp) / "resume"
            out.mkdir()
            ck = out / "lmq_b8_ckpt.npz"
            np.savez(ck, lmq_version=np.asarray(1), lmq_brot=np.asarray(8),
                     lmq_stage=np.asarray(3), lmq_uh=u)
            run = run_in(out, fake_lmq)
            state = seen.pop()
            self.assertEqual(int(state["lmq_stage"]), 3)
            np.testing.assert_array_equal(state["lmq_uh"], u)
            self.assertIn(f"lmq: resume from {ck.resolve()} stage 3",
                          (out / "sweep.log").read_text())

            out = Path(tmp) / "mismatch"
            out.mkdir()
            np.savez(out / "lmq_b8_ckpt.npz", lmq_brot=np.asarray(6), lmq_stage=np.asarray(1))
            with self.assertRaises(ValueError):
                run_in(out, fake_lmq)
            self.assertFalse((out / "grid_b8.npz").exists())

            with self.assertRaises(SystemExit) as cm:  # a quantizer that cannot resume
                run_in(out, no_state_lmq)
            self.assertIn("lmq_b8_ckpt.npz", str(cm.exception))

    def test_out_inside_repo_refused(self):
        mod = _sweep_module()
        args = mod.argparse.Namespace(out=str(ROOT / "tmp_sweep_out_refused"), shape="2,3,2",
                                      data_dir=None)
        with self.assertRaises(SystemExit):
            mod.Run(args)
        self.assertFalse((ROOT / "tmp_sweep_out_refused").exists())


class NoTorchTests(unittest.TestCase):
    def test_module_imports_without_torch_and_fails_clearly(self):
        code = (
            "import sys; sys.modules['torch'] = None\n"
            "from vqcc import dfthcsos_gpu as g\n"
            "assert not g.torch_available()\n"
            "try:\n"
            "    g.GPUModel(None, 0.0, 1, 1, 1, device='cpu')\n"
            "except RuntimeError as e:\n"
            "    assert 'PyTorch' in str(e), e\n"
            "    msg = str(e)\n"
            "    import importlib\n"
            "    cpu = importlib.import_module('vqcc.dfthcsos_compact')\n"
            "    for name in ('lm_fit', 'adam_fit', 'lbfgs_fit'):\n"
            "        assert name in msg and callable(getattr(cpu, name)), name\n"
            "    assert 'vqcc.dfthcsos_compact' in msg, msg\n"
            "    print('ok')\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                             text=True, check=False)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("ok", out.stdout)


if __name__ == "__main__":
    unittest.main()
