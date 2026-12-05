"""GPU (PyTorch) port of the compact dfthcsos factorization fit.

Model and loss as in :mod:`vqcc.dfthcsos_fit` (``FitModel.fg``): ``X_rc = sum_b w[r,b,c]
uh_rb uh_rb^T`` with unit rows ``uh`` (``R x B x N``), ``loss = ||sum_rc X_rc (x) X_rc - M||_F^2``
evaluated in packed ``p <= q`` space (``Xp``: ``R*C x P``, ``P = N(N+1)/2``) with the Gram
trick ``loss = sum(G*G) - 2 sum((Xp Mp) * Xp) + |M|^2``, ``G = Xp Xp^T``.

Pieces
------
* :class:`GPUModel`: ``loss`` / ``loss_grad`` / ``jvp`` / ``vjp`` / Gauss-Newton matvec on torch
  tensors, and ``fg(x)`` with the exact variable layout of ``FitModel.fg`` (numpy in, numpy
  out) so it drops into SciPy L-BFGS-B.  The loss, the gradient and every accept/reject test
  are always float64; only the inner conjugate-gradient matvecs may run in float32
  (``cg_dtype``): the CG only produces a search direction.  Never evaluate the loss itself in
  float32 (``sum(G*G)`` and ``2 sum(Xp Mp * Xp)`` cancel to ~1e-7 relative).
* :func:`lm_fit_gpu`: the Levenberg-Marquardt fitter of the compact pipeline (Gauss-Newton +
  Jacobi-preconditioned CG, steps tangent to the sphere for ``uh``, ``lam`` /3 on accept, x4 on
  reject), same algorithm, logging, history and checkpoint keys (``U, w, Woff, err2, history``
  and the versioned LM resume keys of :mod:`vqcc.dfthcsos_lmstate`) as the CPU ``lm_fit``, so
  CPU and GPU runs are interchangeable and both validate a resumed objective the same way.  ``lambda_penalty`` adds the smooth LCU-norm proxy
  ``mu/4 sum_rc (sum_b sqrt(w_rbc^2 + eps))^2`` as an extra residual block.
* :func:`adam_fit_gpu` (same cosine schedule and checkpoint keys as the CPU ``adam_fit``) and
  :func:`lbfgs_fit_gpu` (SciPy L-BFGS-B driven by :meth:`GPUModel.fg`).
* :func:`packed_target_torch`: the packed target ``Mp`` built from ``M`` on the device.

``device="cpu"`` runs the same code on torch CPU tensors (the reference for GPU parity tests).
torch is imported lazily: this module imports without it and raises a clear error when used.

``mask`` (``R x B x N`` booleans, ``True`` = free component) pins vector components to zero in
all three fitters, as in the CPU fitters; their checkpoints carry it under the key ``mask`` (the
key and meaning ``python -m vqcc.dfthcsos_compact`` writes after pruning), so a pruned state
keeps its zero pattern when resumed on either side.

Own code, ported from our CPU optimizers (:mod:`vqcc.dfthcsos_compact`).  Nothing here reads
competition data except through the caller's ``M`` / ``Mp``.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_lmstate as lmstate

_TORCH = None

_DTYPES = {"float64": "float64", "fp64": "float64", "double": "float64",
           "float32": "float32", "fp32": "float32", "float": "float32"}


def _torch():
    global _TORCH
    if _TORCH is None:
        try:
            import torch  # noqa: PLC0415 (optional dependency, imported on first use)
        except ImportError as exc:  # pragma: no cover - exercised without torch only
            raise RuntimeError(
                "vqcc.dfthcsos_gpu needs PyTorch, which is not installed in this environment; "
                "install it with `pip install -r requirements-gpu.txt` (CUDA wheel index noted "
                "there) or use the numpy CPU fitters lm_fit / adam_fit / lbfgs_fit in "
                "vqcc.dfthcsos_compact") from exc
        _TORCH = torch
    return _TORCH


def torch_available() -> bool:
    try:
        _torch()
    except RuntimeError:
        return False
    return True


def _dtype(d):
    torch = _torch()
    if isinstance(d, torch.dtype):
        return d
    if d is np.float64 or d is float:
        return torch.float64
    if d is np.float32:
        return torch.float32
    try:
        return getattr(torch, _DTYPES[str(d).lower()])
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {d!r} (float64 or float32)") from exc


def _device(device):
    torch = _torch()
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False; "
                           "pass device='cpu' to run on torch CPU tensors")
    return dev


# --------------------------------------------------------------------------------------------
# numpy helpers (same conventions as the CPU compact fitter)
# --------------------------------------------------------------------------------------------


def _err(f) -> float:
    return 1e3 * math.sqrt(max(float(f), 0.0))


def unit_rows(u) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def normalize_state(u, w):
    """Unit vectors with a fixed sign (largest component of each row positive)."""

    uh = unit_rows(u)
    idx = np.argmax(np.abs(uh), axis=2)
    sgn = np.sign(np.take_along_axis(uh, idx[..., None], axis=2))
    sgn[sgn == 0] = 1.0
    return uh * sgn, np.asarray(w, dtype=np.float64)


def save_state(path, u, w, woff, err2, history, extra=None) -> None:
    """Atomic ``.npz`` checkpoint in the CPU fitter's layout."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    payload = {"U": u, "w": w, "Woff": woff, "err2": err2,
               "history": np.asarray([] if history is None else history,
                                     dtype=np.float64).reshape(-1, 3)}
    if extra:
        payload.update({k: _np(v) for k, v in extra.items()})
    np.savez(tmp, **payload)
    os.replace(tmp, path)


def _np(v):
    if _TORCH is not None and isinstance(v, _TORCH.Tensor):
        return v.detach().cpu().numpy()
    return v


def packed_target_numpy(m) -> np.ndarray:
    """``Mp`` exactly as ``FitModel._packed_target`` (numpy, for callers without a FitModel)."""

    mm = np.asarray(m, dtype=np.float64)
    n = int(round(mm.shape[0] ** 0.5))
    iu = np.triu_indices(n)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    a = iu[0] * n + iu[1]
    b = iu[1] * n + iu[0]
    avg = 0.25 * (mm[np.ix_(a, a)] + mm[np.ix_(b, a)] + mm[np.ix_(a, b)] + mm[np.ix_(b, b)])
    return np.ascontiguousarray(avg * scale[:, None] * scale[None, :])


def packed_target_torch(m, device="cuda"):
    """``(Mp, M2)`` from the full ``(N^2, N^2)`` target on ``device`` (float64).

    ``Mp`` is the packed target of ``FitModel._packed_target`` (averaged over the four index
    orderings, scaled by ``sqrt(2)`` off the diagonal), ``M2 = sum(M*M)``.
    """

    torch = _torch()
    dev = _device(device)
    mm = torch.as_tensor(np.asarray(m, dtype=np.float64), device=dev)
    n = int(round(mm.shape[0] ** 0.5))
    if n * n != mm.shape[0]:
        raise ValueError("M must be (N^2, N^2)")
    iu = np.triu_indices(n)
    a = torch.as_tensor(iu[0] * n + iu[1], device=dev)
    b = torch.as_tensor(iu[1] * n + iu[0], device=dev)
    scale = torch.as_tensor(np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0)), device=dev)
    ma, mb = mm[a], mm[b]
    avg = 0.25 * (ma[:, a] + mb[:, a] + ma[:, b] + mb[:, b])
    m2 = float(torch.sum(mm * mm))
    return (avg * scale[:, None] * scale[None, :]).contiguous(), m2


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------


class GPUModel:
    """Packed loss, gradient and Gauss-Newton pieces of the dfthcsos fit on torch tensors.

    ``mp`` (``P x P``, numpy or tensor) and ``m2`` as ``FitModel._packed_target()`` /
    ``FitModel.M2``.  ``dtype`` must stay float64 (loss/gradient); ``cg_dtype`` (float32 or
    float64) is the precision of :meth:`gn_matvec` inside the LM's CG.

    Tensor methods take ``uh`` (``R x B x N`` unit rows) and ``w`` (``R x B x C``); numpy
    arrays are accepted and moved to the device.
    """

    def __init__(self, mp, m2: float, r: int, b: int, c: int, device="cuda",
                 dtype="float64", cg_dtype="float32"):
        torch = _torch()
        self.device = _device(device)
        self.dtype = _dtype(dtype)
        if self.dtype != torch.float64:
            raise ValueError("the loss/gradient dtype must be float64 (fp32 cancels); use "
                             "cg_dtype for reduced-precision CG matvecs")
        self.cg_dtype = _dtype(cg_dtype)
        self.mp = torch.as_tensor(mp, device=self.device).to(self.dtype).contiguous()
        self.m2 = float(m2)
        self.R, self.B, self.C = int(r), int(b), int(c)
        p = int(self.mp.shape[0])
        self.P = p
        self.N = int(round((math.sqrt(8 * p + 1) - 1) / 2))
        if self.N * (self.N + 1) // 2 != p:
            raise ValueError(f"Mp of size {p} is not N(N+1)/2")
        n = self.N
        self.nu = self.R * self.B * n
        iu = np.triu_indices(n)
        self.iu0 = torch.as_tensor(iu[0], device=self.device)
        self.iu1 = torch.as_tensor(iu[1], device=self.device)
        scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        pmap = np.zeros((n, n), dtype=np.int64)
        pmap[iu] = np.arange(p)
        pmap[iu[1], iu[0]] = np.arange(p)
        self.pmap = torch.as_tensor(pmap.ravel(), device=self.device)
        self._scale = {d: torch.as_tensor(scale, device=self.device, dtype=d)
                       for d in (torch.float64, torch.float32)}

    @classmethod
    def from_m(cls, m, r, b, c, device="cuda", cg_dtype="float32"):
        mp, m2 = packed_target_torch(m, device)
        return cls(mp, m2, r, b, c, device=device, cg_dtype=cg_dtype)

    # -- conversions -----------------------------------------------------------------------
    def t(self, a, dtype=None):
        """``a`` as a tensor on the device (float64 unless ``dtype``)."""

        torch = _torch()
        return torch.as_tensor(a, device=self.device).to(dtype or self.dtype)

    def pack(self, u, w) -> np.ndarray:
        return np.concatenate([np.asarray(_np(u), dtype=np.float64).ravel(),
                               np.asarray(_np(w), dtype=np.float64).ravel()])

    def unpack(self, x):
        return (x[: self.nu].reshape(self.R, self.B, self.N),
                x[self.nu:].reshape(self.R, self.B, self.C))

    # -- forward -----------------------------------------------------------------------------
    def atoms(self, uh):
        """``(R, B, P)`` packed ``vec(u u^T)`` of the rows of ``uh``."""

        return uh[..., self.iu0] * uh[..., self.iu1] * self._scale[uh.dtype]

    def xp(self, uh, w, k=None):
        """``(R*C, P)`` packed ``X_rc`` rows (``r``-major)."""

        k = self.atoms(uh) if k is None else k
        return (w.transpose(1, 2) @ k).reshape(self.R * self.C, -1)

    def _f(self, xp, g, xm) -> float:
        return float(torch_sum(g * g) - 2.0 * torch_sum(xm * xp)) + self.m2

    def loss_grad(self, uh, w):
        """``(loss, Xp, gradient wrt Xp)`` (same math as the CPU ``GNModel.loss_grad``)."""

        uh, w = self.t(uh), self.t(w)
        xp = self.xp(uh, w)
        xm = xp @ self.mp
        g = xp @ xp.T
        f = self._f(xp, g, xm)
        return f, xp, 4.0 * (g @ xp - xm)

    def loss(self, uh, w) -> float:
        uh, w = self.t(uh), self.t(w)
        xp = self.xp(uh, w)
        g = xp @ xp.T
        return self._f(xp, g, xp @ self.mp)

    def err_mha(self, u, w) -> float:
        return _err(self.loss(_t_unit(self.t(u)), w))

    # -- derivatives -------------------------------------------------------------------------
    def jvp(self, uh, w, k, du, dw):
        """``dXp`` (``R*C x P``) of a step ``(du, dw)`` at ``(uh, w)`` (``k = atoms(uh)``)."""

        sc = self._scale[du.dtype]
        dk = (du[..., self.iu0] * uh[..., self.iu1] + uh[..., self.iu0] * du[..., self.iu1]) * sc
        return (dw.transpose(1, 2) @ k + w.transpose(1, 2) @ dk).reshape(self.R * self.C, -1)

    def vjp(self, uh, w, k, gx):
        """``(gu, gw)`` of an ``Xp``-gradient ``gx``; ``gu`` tangent to the unit sphere."""

        r, c, n = self.R, self.C, self.N
        gx = gx.reshape(r, c, -1)
        gw = k @ gx.transpose(1, 2)  # (r, b, c)
        z = w @ (gx / self._scale[gx.dtype])  # (r, b, P): sum_c w_rbc * gx_rc / scale
        zf = z[..., self.pmap].reshape(r, self.B, n, n)  # symmetric unpack
        gu = 2.0 * (zf @ uh.unsqueeze(-1)).squeeze(-1)
        gu = gu - uh * torch_sum(uh * gu, dim=2, keepdim=True)
        return gu, gw

    def gn_matvec(self, ctx, du, dw, lam: float = 0.0):
        """``(H_GN + lam D) (du, dw)`` at the point captured by :meth:`gn_context`.

        ``lam = 0`` is the plain Gauss-Newton product.  ``lam != 0`` adds ``lam * D`` with the
        damping diagonal ``D = (du_diag, dw_diag)`` that must have been given to
        :meth:`gn_context` (the LM uses the Jacobi diagonal of ``H_GN``); otherwise ValueError.
        """

        msk = ctx["mask"]
        if msk is not None:
            du = du * msk
        dx = self.jvp(ctx["uh"], ctx["w"], ctx["k"], du, dw)
        xp = ctx["xp"]
        hx = 4.0 * ((xp @ dx.T) @ xp + ctx["gram"] @ dx)
        hu, hw = self.vjp(ctx["uh"], ctx["w"], ctx["k"], hx)
        if msk is not None:
            hu = hu * msk
        pd = ctx.get("pd")
        if pd is not None:
            hw = hw + ctx["half_mu"] * pd * torch_sum(pd * dw, dim=1, keepdim=True)
        if lam:
            if ctx.get("du_diag") is None or ctx.get("dw_diag") is None:
                raise ValueError("gn_matvec(lam != 0) needs the damping diagonal: pass "
                                 "du_diag= and dw_diag= to gn_context()")
            hu = hu + lam * ctx["du_diag"] * du
            hw = hw + lam * ctx["dw_diag"] * dw
        return hu, hw

    def gn_context(self, uh, w, xp, dtype=None, mask=None, pd=None, mu=0.0, k=None,
                   du_diag=None, dw_diag=None):
        """Matvec operands at ``(uh, w)`` cast to ``dtype`` (default ``cg_dtype``).

        ``du_diag`` (``R x B x N``) and ``dw_diag`` (``R x B x C``) are the damping diagonal
        used by ``gn_matvec(..., lam != 0)``; without them only ``lam = 0`` is allowed.
        """

        d = dtype or self.cg_dtype
        gram = xp @ xp.T
        k = self.atoms(uh) if k is None else k
        ctx = {"uh": uh.to(d), "w": w.to(d), "k": k.to(d), "xp": xp.to(d),
               "gram": gram.to(d), "mask": None if mask is None else mask.to(d)}
        if pd is not None and mu:
            ctx["pd"], ctx["half_mu"] = pd.to(d), 0.5 * float(mu)
        if (du_diag is None) != (dw_diag is None):
            raise ValueError("give both du_diag and dw_diag (or neither)")
        if du_diag is not None:
            ctx["du_diag"] = self.t(du_diag, d).expand(self.R, self.B, self.N)
            ctx["dw_diag"] = self.t(dw_diag, d).expand(self.R, self.B, self.C)
        return ctx

    # -- FitModel-compatible flat interface --------------------------------------------------
    def fg_torch(self, x):
        """``(loss, flat gradient tensor)`` for a flat float64 tensor ``x = [u, w]``."""

        u, w = self.unpack(x)
        nrm = torch_norm(u)
        uh = u / nrm
        f, xp, gx = self.loss_grad(uh, w)
        gu, gw = self.vjp(uh, w, self.atoms(uh), gx)
        return f, _cat(gu / nrm, gw)

    def fg(self, x):
        """``(loss, gradient)`` as numpy, layout and math of ``FitModel.fg`` (L-BFGS-B ready)."""

        f, g = self.fg_torch(self.t(np.asarray(x, dtype=np.float64)))
        return f, g.cpu().numpy()


def torch_sum(a, **kw):
    return _TORCH.sum(a, **kw)


def torch_norm(u):
    return _TORCH.linalg.vector_norm(u, dim=-1, keepdim=True)


def _t_unit(u):
    return u / torch_norm(u)


def _cat(a, b):
    return _TORCH.cat([a.reshape(-1), b.reshape(-1)])


def _dot64(a, b) -> float:
    """``<a, b>`` accumulated in float64 (CG scalars stay stable with float32 vectors)."""

    return float(_TORCH.sum(a * b, dtype=_TORCH.float64))


def _model_for(mp, m2, w, device, cg_dtype, model):
    if model is not None:
        return model
    r, b, c = np.asarray(_np(w)).shape
    return GPUModel(mp, m2, r, b, c, device=device, cg_dtype=cg_dtype)


def _mask_np(mask, model):
    """``mask`` as an ``(R, B, N)`` bool array (``None`` stays ``None``)."""

    if mask is None:
        return None
    m = np.asarray(_np(mask)).astype(bool)
    if m.shape != (model.R, model.B, model.N):
        raise ValueError(f"mask has shape {m.shape}, expected {(model.R, model.B, model.N)}")
    return m


def _with_mask(extra, mask):
    """Checkpoint extras plus the ``mask`` key (when there is a mask)."""

    if mask is None:
        return extra
    return {**(extra or {}), "mask": mask}


def _hist(history):
    return [] if history is None else [tuple(h) for h in np.asarray(history).reshape(-1, 3)]


# --------------------------------------------------------------------------------------------
# Levenberg-Marquardt
# --------------------------------------------------------------------------------------------


def lm_fit_gpu(mp, m2, u, w, iters: int, *, cg_iters: int = 60, lam: float = 1e-2,
               cg_dtype="float64", lambda_penalty: float = 0.0, penalty_eps: float = 1e-8,
               mask=None, every: int = 10, ckpt=None, log=print,
               max_seconds: float | None = None, woff=None, history=None, state=None,
               state_out: dict | None = None, device="cuda", model: GPUModel | None = None,
               frozen=None):
    """Levenberg-Marquardt (Gauss-Newton + Jacobi-preconditioned CG) on ``(unit U, w)``.

    The algorithm of the CPU ``lm_fit``: each outer step solves ``(H_GN + lam diag(H_GN)) v =
    -g`` by ``cg_iters`` preconditioned CG steps (diagonal exact for ``w``, a per-atom scalar for
    ``U``), takes ``U <- normalize(U + dU)``, ``w <- w + dw`` if the (float64) objective
    decreases (``lam`` /3, floor 1e-9) or rejects it (``lam`` x4, give up above 1e6).  The CG
    vectors, scalars and the damping term are float64; with ``cg_dtype`` float32 only the
    Gauss-Newton product ``H p`` (the expensive part) runs in float32.  float32 CG is ~6x
    faster per step but each step gains a little less (its matmul accumulation error, ~3e-7
    relative, blurs the small-eigenvalue directions the undamped late steps use): about 10%
    more ``cg_iters`` in float32 matches the float64 trajectory.  ``mask`` pins vector
    components to zero.  ``lambda_penalty`` (``mu``) adds ``mu/4 sum_rc (sum_b sqrt(w_rbc^2 +
    eps))^2`` (err2 in the log/history stays the fit error alone; ``lam_h2`` is logged).
    ``frozen`` (``R x B`` booleans) keeps those vectors exactly fixed (only their weights move),
    as the LM row quantizer needs (the CPU ``lm_fit`` of the compact-quantizer branch has the
    same option; the one in :mod:`vqcc.dfthcsos_compact` on main does not).

    Checkpoints (every ``every`` steps and when the loop ends) hold ``U, w, Woff, err2,
    history`` plus the versioned LM resume keys of :mod:`vqcc.dfthcsos_lmstate` (``lm_lam``,
    ``lm_step``, ``lm_U``, ``lm_w``, ``lm_version`` and the objective/configuration
    ``lm_lambda_penalty``, ``lm_penalty_eps``, ``lm_cg_iters``, ``lm_frozen``, ``lm_mask``;
    the same schema as the CPU ``lm_fit``) and ``mask`` if given.  ``state`` (such a dict, from
    a CPU or GPU run) resumes exactly; as on the CPU it raises ``ValueError`` if the call's
    configuration differs from the stored one (``cg_dtype`` is not part of it) or if the LM keys
    carry no ``lm_version`` (GPU checkpoints written before the schema was shared): pass
    ``state=None`` (CLI ``--lm-restart``) to start a new LM run from such a file's ``U``/``w``.  Returns ``(U, w, err2,
    history)`` (numpy float64, ``normalize_state``-d); ``state_out`` receives the final resume
    keys.
    """

    torch = _torch()
    model = _model_for(mp, m2, w, device, cg_dtype, model)
    cgd = _dtype(cg_dtype) if cg_dtype is not None else model.cg_dtype
    r, b, c = model.R, model.B, model.C
    mask = _mask_np(mask, model)
    msk = None if mask is None else model.t(mask.astype(np.float64))
    fz = None
    if frozen is not None:  # 1 = free vector, 0 = frozen (exactly kept)
        fz = model.t((~np.asarray(frozen, bool))[..., None].astype(np.float64))
    # matvec mask: pinned components and frozen rows
    mmask = msk if fz is None else (fz.expand(r, b, model.N) if msk is None else msk * fz)
    hist = _hist(history)
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)
    step0 = 0
    cfg = lmstate.lm_config(r, b, model.N, lambda_penalty, penalty_eps, cg_iters, frozen, mask)
    if lmstate.has_lm_state(state):
        lmstate.check_lm_config(state, cfg)
        uh = model.t(np.asarray(state["lm_U"], dtype=np.float64))
        w = model.t(np.asarray(state["lm_w"], dtype=np.float64))
        lam = float(state["lm_lam"])
        step0 = int(state["lm_step"])
    else:
        uh0, w0 = normalize_state(_np(u), _np(w))
        if msk is not None:
            uh0 = unit_rows(uh0 * _np(msk))
        uh, w = model.t(uh0), model.t(w0)
    mu = float(lambda_penalty)

    def pen(wv):
        phi = torch.sqrt(wv * wv + penalty_eps)
        sc = phi.sum(dim=1)  # (r, c)
        return 0.25 * mu * float(torch.sum(sc * sc)), sc, wv / phi

    f, xp, gx = model.loss_grad(uh, w)
    pf, ps, pd = pen(w) if mu else (0.0, None, None)
    t0 = time.time()

    def resume_keys(done):
        return lmstate.lm_resume_keys(lam, step0 + done, _np(uh), _np(w), cfg)

    def lam_h2():
        return 0.25 * float(torch.sum(torch.abs(w).sum(dim=1) ** 2))

    step = 0
    for step in range(1, int(iters) + 1):
        k = model.atoms(uh)
        gu, gw = model.vjp(uh, w, k, gx)
        if mu:
            gw = gw + 0.5 * mu * ps[:, None, :] * pd
        if mmask is not None:
            gu = gu * mmask
        # Jacobi preconditioner = diagonal of the GN Hessian: exact for w,
        # 4[(Xp_rc.K_rb)^2 + |Xp_rc|^2]; for u a per-atom scalar 8 sum_c w^2 |Xp_rc|^2
        xr = xp.reshape(r, c, -1)
        xn = torch.sum(xr * xr, dim=2)  # (r, c)
        xk = k @ xr.transpose(1, 2)  # (r, b, c)
        dw_diag = 4.0 * (xk * xk + xn[:, None, :])
        if mu:
            dw_diag = dw_diag + 0.5 * mu * pd * pd
        du_diag = (8.0 * torch.einsum("rbc,rc->rb", w * w, xn))[..., None].expand_as(uh)
        floor = 1e-12 * max(float(dw_diag.max()), float(du_diag.max()), 1e-300)
        dw_diag = torch.clamp(dw_diag, min=floor)
        du_diag = torch.clamp(du_diag, min=floor).contiguous()
        if fz is not None:
            du_diag = torch.where(fz > 0, du_diag, torch.ones_like(du_diag))
        low = cgd != model.dtype
        ctx = model.gn_context(uh, w, xp, dtype=cgd, mask=mmask, pd=pd, mu=mu, k=k,
                               **({} if low else {"du_diag": du_diag, "dw_diag": dw_diag}))

        def amul(pu, pw):
            """``(H + lam D) p``; with a low ``cg_dtype`` only ``H p`` runs in it."""

            if not low:
                return model.gn_matvec(ctx, pu, pw, lam)
            hu, hw = model.gn_matvec(ctx, pu.to(cgd), pw.to(cgd))
            return (hu.to(model.dtype) + lam * du_diag * pu,
                    hw.to(model.dtype) + lam * dw_diag * pw)

        while True:
            # preconditioned CG on (H + lam diag(H)) v = -g (vectors and scalars in float64)
            vu, vw = torch.zeros_like(gu), torch.zeros_like(gw)
            ru, rw = -gu, -gw
            pre_u, pre_w = 1.0 / ((1.0 + lam) * du_diag), 1.0 / ((1.0 + lam) * dw_diag)
            zu, zw = ru * pre_u, rw * pre_w
            pu, pw = zu.clone(), zw.clone()
            rz = _dot64(ru, zu) + _dot64(rw, zw)
            rz0 = rz
            for _ in range(int(cg_iters)):
                au, aw = amul(pu, pw)
                pap = _dot64(pu, au) + _dot64(pw, aw)
                if pap <= 0:
                    break
                alpha = rz / pap
                vu += alpha * pu
                vw += alpha * pw
                ru -= alpha * au
                rw -= alpha * aw
                zu, zw = ru * pre_u, rw * pre_w
                rz_new = _dot64(ru, zu) + _dot64(rw, zw)
                if rz_new < 1e-14 * rz0:
                    break
                beta = rz_new / rz
                pu = zu + beta * pu
                pw = zw + beta * pw
                rz = rz_new
            if fz is not None:
                vu = vu * fz
            uh_t = _t_unit(uh + vu)
            if fz is not None:  # frozen rows keep their exact (grid) values
                uh_t = torch.where(fz > 0, uh_t, uh)
            w_t = w + vw
            f_t = model.loss(uh_t, w_t)
            pf_t = pen(w_t)[0] if mu else 0.0
            if f_t + pf_t < f + pf:
                uh, w = uh_t, w_t
                f, xp, gx = model.loss_grad(uh, w)
                if mu:
                    pf, ps, pd = pen(w)
                lam = max(lam / 3.0, 1e-9)
                break
            lam *= 4.0
            if lam > 1e6:
                break
        stopping = lam > 1e6 or bool(max_seconds and time.time() - t0 > max_seconds)
        if step % every == 0 or step == iters or stopping:
            hist.append((it0 + step, _err(f), t_off + time.time() - t0))
            extra = f" lam_h2 {lam_h2():.1f}" if mu else ""
            log(f"  lm step {it0 + step} err2 {_err(f):.4f} mHa{extra} lam {lam:.2e} "
                f"({t_off + time.time() - t0:.0f}s)")
            if ckpt:
                save_state(ckpt, *normalize_state(_np(uh), _np(w)), woff, _err(f), hist,
                           extra=_with_mask(resume_keys(step), mask))
        if stopping:
            break
    if state_out is not None:
        state_out.clear()
        state_out.update(resume_keys(step))
    uu, ww = normalize_state(_np(uh), _np(w))
    return uu, ww, _err(f), hist


# --------------------------------------------------------------------------------------------
# Adam and L-BFGS
# --------------------------------------------------------------------------------------------


def adam_fit_gpu(mp, m2, u, w, steps: int, *, lr: float = 2e-3, lr_end: float = 1e-4,
                 ckpt=None, every: int = 500, mask=None, woff=None, history=None, log=print,
                 state=None, state_out: dict | None = None, device="cuda",
                 model: GPUModel | None = None):
    """Adam on ``(U, w)`` with cosine-decayed step ``lr -> lr_end``: the CPU ``adam_fit``
    (same schedule, ``U`` rows renormalized each step, ``w`` step scaled by the RMS of ``w``,
    best point returned, same checkpoint/resume keys ``adam_*`` / ``best_*``, plus ``mask``
    when given) on the device."""

    torch = _torch()
    model = _model_for(mp, m2, w, device, "float64", model)
    r, b, c = model.R, model.B, model.C
    nu = model.nu
    mask = _mask_np(mask, model)
    msk = None if mask is None else model.t(mask.astype(np.float64)).reshape(-1)
    hist = _hist(history)
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)

    def project(x):
        if msk is not None:
            x = x.clone()
            x[:nu] *= msk
        return x

    def fgm(x):
        f, g = model.fg_torch(project(x))
        if msk is not None:
            g = g.clone()
            g[:nu] *= msk
        return f, g

    if isinstance(state, (tuple, list)):
        state = {"adam_m1": state[0], "adam_m2": state[1], "adam_t": state[2]}
    exact = state is not None and "adam_x" in state
    if exact:
        x = model.t(np.asarray(state["adam_x"], dtype=np.float64))
        wscale = float(state["adam_wscale"])
    else:
        uu, ww = normalize_state(_np(u), _np(w))
        x = project(model.t(model.pack(uu, ww)))
        wscale = float(np.sqrt(np.mean(np.asarray(_np(w)) ** 2))) or 1.0
    m1 = torch.zeros_like(x) if state is None else model.t(np.asarray(state["adam_m1"]))
    mv = torch.zeros_like(x) if state is None else model.t(np.asarray(state["adam_m2"]))
    t = 0 if state is None else int(state["adam_t"])
    t_start = t
    step_scale = torch.ones_like(x)
    step_scale[nu:] = wscale
    beta1, beta2, eps = 0.9, 0.999, 1e-12
    t0 = time.time()
    best = (float("inf"), x)
    total = t + int(steps)
    stop = total
    if exact:
        best = (float(state["adam_best_f"]), model.t(np.asarray(state["adam_best_x"])))
        horizon = int(state["adam_total"])
        if t < horizon:
            total, stop = horizon, min(horizon, t + int(steps))
    f = float("nan")

    def resume_keys(fx):
        fb, xb = (fx, x) if fx < best[0] else best
        bu, bw = normalize_state(*model.unpack(_np(xb)))
        return {"adam_m1": _np(m1), "adam_m2": _np(mv), "adam_t": t, "adam_total": total,
                "adam_wscale": wscale, "adam_x": _np(x), "adam_best_x": _np(best[1]),
                "adam_best_f": best[0], "best_U": bu, "best_w": bw, "best_err2": _err(fb)}

    while t < stop:
        f, g = fgm(x)
        if f < best[0]:
            best = (f, x.clone())
        t += 1
        m1 = beta1 * m1 + (1 - beta1) * g
        mv = beta2 * mv + (1 - beta2) * g * g
        mh = m1 / (1 - beta1 ** t)
        vh = mv / (1 - beta2 ** t)
        frac = min(1.0, t / max(total, 1))
        a = lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * frac))
        x = x - a * step_scale * mh / (torch.sqrt(vh) + eps * torch.clamp(step_scale, min=1e-30))
        uu, ww = model.unpack(x)
        x = project(_cat(_t_unit(uu), ww))
        if t % every == 0 or t == stop:
            fx = fgm(x)[0]
            fb = min(best[0], fx)
            hist.append((it0 + t - t_start, _err(fb), t_off + time.time() - t0))
            log(f"  adam step {t} err2 {_err(f):.4f} best {_err(fb):.4f} mHa "
                f"({t_off + time.time() - t0:.0f}s)")
            if ckpt:
                save_state(ckpt, *normalize_state(*model.unpack(_np(x))), woff, _err(fx), hist,
                           extra=_with_mask(resume_keys(fx), mask))
    fl = fgm(x)[0]
    if state_out is not None:
        state_out.clear()
        state_out.update(resume_keys(fl))
    if fl < best[0]:
        best = (fl, x)
    bu, bw = normalize_state(*model.unpack(_np(best[1])))
    return bu, bw, _err(best[0]), hist


def lbfgs_fit_gpu(mp, m2, u, w, iters: int, *, chunk: int = 500, mask=None, woff=None,
                  ckpt=None, history=None, log=print, maxcor: int = 30,
                  min_rel_gain: float = 0.0, device="cuda", model: GPUModel | None = None):
    """SciPy L-BFGS-B in chunks of ``chunk`` iterations driven by :meth:`GPUModel.fg`: the CPU
    ``lbfgs_fit`` (warm restart per chunk, state saved to ``ckpt`` after each, with ``mask``
    when given)."""

    from scipy.optimize import minimize

    model = _model_for(mp, m2, w, device, "float64", model)
    r, c = model.R, model.C
    nu = model.nu
    mask = _mask_np(mask, model)
    mflat = None if mask is None else mask.ravel()

    def project(x):
        if mflat is not None:
            x = x.copy()
            x[:nu] *= mflat
        return x

    def fgm(x):
        f, g = model.fg(project(x))
        if mflat is not None:
            g[:nu] *= mflat
        return f, g

    hist = _hist(history)
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)
    uu, ww = normalize_state(_np(u), _np(w))
    x = project(model.pack(uu, ww))
    e = _err(fgm(x)[0])
    t0 = time.time()
    done = 0
    while done < iters:
        n_it = min(chunk, iters - done)
        res = minimize(fgm, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": n_it, "maxcor": maxcor, "ftol": 1e-16,
                                "gtol": 1e-14})
        x = project(res.x)
        uu, ww = normalize_state(*model.unpack(x))
        x = project(model.pack(uu, ww))
        e_new = _err(res.fun)
        done += max(int(res.nit), 1)
        hist.append((it0 + done, e_new, t_off + time.time() - t0))
        log(f"  lbfgs it {it0 + done} err2 {e_new:.4f} mHa ({t_off + time.time() - t0:.0f}s)")
        if ckpt:
            save_state(ckpt, uu, ww, woff, e_new, hist, extra=_with_mask(None, mask))
        gain = (e - e_new) / max(e, 1e-30)
        e = e_new
        if res.nit < n_it or gain < min_rel_gain:
            break
    uu, ww = normalize_state(*model.unpack(x))
    return uu, ww, e, hist
