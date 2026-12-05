"""Data-free tests of vqcc/dfthcsos_gpu.py (torch port of the dfthcsos fit) on tiny N=7 problems.

Without torch everything skips: under pytest the whole file (``importorskip``), under plain
unittest (CI installs requirements-baseline.txt only: no torch, no pytest) every class but the
no-torch import check.  The CUDA parity tests also skip when ``torch.cuda.is_available()`` is
False.
"""

from __future__ import annotations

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
            "    print('ok')\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                             text=True, check=False)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("ok", out.stdout)


if __name__ == "__main__":
    unittest.main()
