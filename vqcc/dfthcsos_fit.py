"""Group-compression fitter for the dfthcsos THC factorization (shape ``(R, B, C)``).

Model: ``X_rc = sum_b w[r,b,c] * u_rb u_rb^T`` with ``u_rb`` normalised, fitted so that

    sum_rc X_rc (x) X_rc  ~  M  =  tei + (S (x) I + I (x) S) / 2          (an ``N^2 x N^2`` matrix)

in the Frobenius norm (``err2 = sqrt(loss)``, reported in mHa).  The loss and its gradient are
analytic (:meth:`FitModel.fg`), minimised with L-BFGS.  The identity offsets ``Woff`` (``R x C``)
are not fitted: ``H2_I = Woff + w.sum(axis=1)``.

Compression pipeline (:func:`compress`):

1. ``truncate_c``: per group ``r`` the ``B x C`` matrix ``w[r]`` is rotated by the right singular
   vectors of itself (an orthogonal ``C x C`` gauge, which leaves the loss unchanged) and the
   weakest columns are cut; ``Woff[r]`` is rotated with the same matrix.
2. ``drop_scores`` ranks groups by the loss after removing each one (no refit; computed from the
   Gram matrix of all ``X_rc``); the cheapest are dropped and the remaining variables are
   refitted (``refit``) after each drop.

Credits: dropping groups with a refit after each drop is a technique published by Ahmed Berat
Ozer; this is our own implementation.  The SVD column truncation is the standard rank
truncation of the per-group weight matrix.  Everything is deterministic (no random numbers).

Data provenance: the target and the starting factorization are read at run time from
``--data-dir`` (the official verifier's reference loader and the baseline ``submission.npz``);
nothing derived from them is stored in the repository.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np


def load_target(data_dir):
    """``(ref, fixed_shifts, M)`` with ``M`` symmetric ``(N^2, N^2)`` from the official loaders."""

    root = str(Path(data_dir) / "verifiers")
    if root not in sys.path:
        sys.path.insert(0, root)
    from dfthcsos.scoreinfra import reference as refmod  # type: ignore
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower  # type: ignore

    ref = refmod.load_reference(refmod.check_fcidump())
    fs = refmod.load_fixed_shifts()
    n = ref["oei"].shape[0]
    s = np.asarray(symmetric_from_lower(fs["Hsym_lower"], n), dtype=np.float64)
    return ref, fs, build_target(np.array(ref["tei"], dtype=np.float64), s)


def build_target(tei, s) -> np.ndarray:
    """``M`` from the two-electron tensor ``tei[p,q,r,s]`` and the symmetric shift ``S``."""

    n = tei.shape[0]
    eye = np.eye(n)
    m = np.array(tei, dtype=np.float64)
    m += 0.5 * (s[:, :, None, None] * eye[None, None] + eye[:, :, None, None] * s[None, None])
    m = m.reshape(n * n, n * n)
    return 0.5 * (m + m.T)


class FitModel:
    """Loss/gradient of the THC fit for shape ``(R, B, C)``; variables ``x = [U.ravel(), w.ravel()]``."""

    def __init__(self, m, r: int, b: int, c: int):
        self.M, self.R, self.B, self.C = m, int(r), int(b), int(c)
        self.N = int(round(m.shape[0] ** 0.5))
        if self.N * self.N != m.shape[0]:
            raise ValueError("M must be (N^2, N^2)")
        self.M2 = float(np.sum(m * m))
        self.nu = self.R * self.B * self.N

    def pack(self, u, w) -> np.ndarray:
        return np.concatenate([np.asarray(u, dtype=np.float64).ravel(),
                               np.asarray(w, dtype=np.float64).ravel()])

    def unpack(self, x):
        return (x[: self.nu].reshape(self.R, self.B, self.N),
                x[self.nu:].reshape(self.R, self.B, self.C))

    def fg(self, x):
        """``(loss, gradient)``; ``loss = ||sum_rc X_rc (x) X_rc - M||_F^2``."""

        r, b, c, n = self.R, self.B, self.C, self.N
        u, w = self.unpack(x)
        nrm = np.linalg.norm(u, axis=2, keepdims=True)
        uh = u / nrm
        xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, w, optimize=True).reshape(r * c, n * n)
        xm = xs @ self.M
        g = xs @ xs.T
        f = float(np.sum(g * g) - 2.0 * np.sum(xm * xs) + self.M2)
        d = (4.0 * (g @ xs - xm)).reshape(r, c, n, n)
        d = 0.5 * (d + np.swapaxes(d, 2, 3))
        du = np.einsum("rcpq,rbq->rcbp", d, uh, optimize=True)
        gw = np.einsum("rcbp,rbp->rbc", du, uh, optimize=True)
        guh = 2.0 * np.einsum("rcbp,rbc->rbp", du, w, optimize=True)
        gu = (guh - uh * np.sum(uh * guh, axis=2, keepdims=True)) / nrm
        return f, np.concatenate([gu.ravel(), gw.ravel()])

    def loss(self, u, w) -> float:
        return self.fg(self.pack(u, w))[0]

    def err_mha(self, u, w) -> float:
        return 1e3 * float(np.sqrt(max(self.loss(u, w), 0.0)))


def refit(m, u, w, iters: int, tag: str = "", verbose: bool = True):
    """L-BFGS on ``(U, w)`` for ``iters`` iterations; returns ``(U, w, err2_mHa)``."""

    from scipy.optimize import minimize

    r, b, c = w.shape
    model = FitModel(m, r, b, c)
    t0 = time.time()
    res = minimize(model.fg, model.pack(u, w), jac=True, method="L-BFGS-B",
                   options={"maxiter": int(iters), "maxcor": 30, "ftol": 1e-16, "gtol": 1e-14})
    u2, w2 = model.unpack(res.x)
    err = 1e3 * float(np.sqrt(max(res.fun, 0.0)))
    if verbose:
        print(f"  refit{tag} R{r} C{c} {iters}it -> err2 {err:.3f} mHa "
              f"({time.time() - t0:.0f}s)", flush=True)
    return u2.copy(), w2.copy(), err


def truncate_c(w, woff, c2: int):
    """Per-group SVD gauge of ``w[r]`` (``B x C``) keeping ``c2`` columns; ``woff`` follows.

    Error-free when ``c2 >= rank(w[r])`` for every group.  Returns ``(w2, woff2)``.
    """

    w = np.asarray(w, dtype=np.float64)
    woff = np.asarray(woff, dtype=np.float64)
    r, b, c = w.shape
    if not 1 <= c2 <= c:
        raise ValueError(f"c2 must be in [1, {c}]")
    w2 = np.zeros((r, b, c2))
    off2 = np.zeros((r, c2))
    for g in range(r):
        _, _, vt = np.linalg.svd(w[g], full_matrices=True)
        q = vt.T[:, :c2]
        w2[g] = w[g] @ q
        off2[g] = woff[g] @ q
    return w2, off2


def drop_scores(m, u, w):
    """``(losses, loss0)``: the loss after removing each group ``r`` (no refit), and the full loss."""

    r, b, c = w.shape
    n = u.shape[2]
    uh = u / np.linalg.norm(u, axis=2, keepdims=True)
    xs = np.einsum("rbp,rbq,rbc->rcpq", uh, uh, w, optimize=True).reshape(r * c, n * n)
    g = xs @ xs.T
    lin = np.einsum("ij,ij->i", xs @ m, xs)
    m2 = float(np.sum(m * m))
    f0 = float(np.sum(g * g) - 2 * lin.sum() + m2)
    out = np.zeros(r)
    for k in range(r):
        keep = np.ones(r * c, bool)
        keep[k * c:(k + 1) * c] = False
        gk = g[np.ix_(keep, keep)]
        out[k] = np.sum(gk * gk) - 2 * lin[keep].sum() + m2
    return out, f0


def load_baseline_factorization(data_dir):
    """``(U, w, Woff)`` of the organisers' baseline (``Woff = H2_I - w.sum(1)``), float64."""

    path = Path(data_dir) / "sample_submission" / "dfthcsos" / "submission.npz"
    with np.load(path, allow_pickle=False) as z:
        u = z["U"].astype(np.float64)
        w = z["W"].astype(np.float64)
        woff = z["H2_I"].astype(np.float64) - w.sum(axis=1)
    return u, w, woff


def save_factorization(path, u, w, woff, err2) -> None:
    np.savez(path, U=u, w=w, Woff=woff, err2=err2)


def compress(data_dir, c: int, targets, per_drop_iters: int = 150, save_iters: int = 1500,
             out_prefix: str = "comp", start=None, drop_fraction: float = 0.06):
    """Baseline -> ``C`` columns -> successive group counts ``targets`` (descending).

    ``start`` is an optional ``(U, w, Woff)`` instead of the baseline.  Writes
    ``{out_prefix}_R{R}_C{C}.npz`` (keys ``U, w, Woff, err2``) for the C-truncated start and for
    each target; returns the final ``(U, w, Woff, err2)``.
    """

    _, _, m = load_target(data_dir)
    u, w, woff = start if start is not None else load_baseline_factorization(data_dir)
    r, b, c0 = w.shape
    print(f"start R{r} B{b} C{c0} err2 {FitModel(m, r, b, c0).err_mha(u, w):.3f} mHa", flush=True)
    if c < c0:
        w, woff = truncate_c(w, woff, c)
        print(f"C->{c} truncated err2 {FitModel(m, r, b, c).err_mha(u, w):.3f} mHa", flush=True)
    u, w, e = refit(m, u, w, save_iters, " C")
    save_factorization(f"{out_prefix}_R{r}_C{c}.npz", u, w, woff, e)
    for target in sorted({int(t) for t in targets}, reverse=True):
        while w.shape[0] > target:
            r = w.shape[0]
            k = max(1, min(r - target, int(round(r * drop_fraction))))
            sc, _ = drop_scores(m, u, w)
            drop = np.argsort(sc, kind="stable")[:k]
            keep = np.setdiff1d(np.arange(r), drop)
            print(f" drop {list(map(int, drop))} (R {r}->{len(keep)}), err2 no-refit "
                  f"{1e3 * np.sqrt(max(np.sort(sc)[k - 1], 0)):.2f}", flush=True)
            u, w, woff = u[keep], w[keep], woff[keep]
            u, w, e = refit(m, u, w, per_drop_iters)
        u, w, e = refit(m, u, w, save_iters, f" save R{target}")
        save_factorization(f"{out_prefix}_R{target}_C{c}.npz", u, w, woff, e)
    return u, w, woff, e
